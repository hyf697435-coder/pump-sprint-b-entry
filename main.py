#!/usr/bin/env python3
"""Pump.fun Paper Sprint strategy bot (stdin/stdout NDJSON).

Protocol: harness sends `hello` (seed/universe/capital/caps/fees),
then per-slot `batch` messages (events/marks/fills/account), finally
`done`.  Each batch is answered with one line
{"type": "reply", "seq": <seq>, "orders": [...]}.

Strategy, in brief:
  * Tiered entries.  Tier 1 requires real buy-side momentum
    (positive short/medium returns, buy-pressure, enough reserve).
    If that produces no trades -- e.g. real reserves are small, price
    moves per slot are tiny, or fields arrive in an unexpected shape
    -- tier 2/3 fall back to small qualifying trades on the best
    available coins so the round-trip quota is actually reached.
    Field parsing is deliberately permissive (mapping-style marks,
    mint_address/price_sol_per_token-style names, nested pools).
  * Anti-overtrading: at most one buy per batch with a minimum
    spacing between buy batches, one buy per coin ever, and long
    holds.  At 125 bps/side, churn is the main cost; after the
    quota the default state is cash.
  * Position size is up to 0.3 SOL for tier 1 and only 0.02 SOL
    for fallback tiers (capital is 10 SOL, at most 5 positions,
    2 after the quota), always <= 0.9% of known reserve.
  * Exits: wide stop-loss, trailing stop after a good run,
    take-profit, long time stop, momentum reversal, and immediate
    exit when reserve (liquidity) collapses.
  * At least 20 distinct coins must complete a >= 0.01 SOL round
    trip: fallback farming runs only until progress reaches 22
    coins, then stops; everything is sold near the horizon end.
  * Drawdown guard: sizing shrinks as drawdown grows; beyond ~45%
    everything is sold and buying stops (hard limit is 50%).
  * Deterministic: the only randomness is a seeded tie-break jitter
    from hello.seed.  No clock, no environment reads.
"""

import json
import math
import random
import sys
from collections import deque
from functools import lru_cache

SOL = 1_000_000_000
FEE_BPS_DEFAULT = 125
FIXED_FEE_LAMPORTS = 105_000

_B58_INDEX = {c: i for i, c in enumerate(
    "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz")}


@lru_cache(maxsize=None)
def _valid_mint(mint):
    """True iff mint is base58 decoding to exactly 32 bytes (a pubkey).

    Guards against permissive field parsing mistaking some other
    string (field name, symbol, id) for a mint: ordering with such a
    value is a protocol violation, so those coins are skipped.
    """
    if not isinstance(mint, str) or not 32 <= len(mint) <= 44:
        return False
    value = 0
    for ch in mint:
        digit = _B58_INDEX.get(ch)
        if digit is None:
            return False
        value = value * 58 + digit
    leading_ones = len(mint) - len(mint.lstrip("1"))
    body = (value.bit_length() + 7) // 8 if value else 0
    return leading_ones + body == 32


# ----------------------------------------------------------------------
# Flexible field extraction (harness field names may vary in detail)
# ----------------------------------------------------------------------

def _num(value):
    """Return float(value) for int/float/decimal-string, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _get(d, keys):
    if not isinstance(d, dict):
        return None
    for k in keys:
        if k in d:
            v = _num(d[k])
            if v is not None:
                return v
    return None


def _mint_of(d):
    if not isinstance(d, dict):
        return None
    for k in ("mint", "mint_address", "token_mint", "coin_mint",
              "mint_id", "token_address", "coin_id", "token_id",
              "coin", "token", "symbol", "ticker", "address", "id"):
        v = d.get(k)
        if isinstance(v, str) and v:
            return v
    for k, v in d.items():
        if "mint" in k.lower() and isinstance(v, str) and v:
            return v
    return None


def _reserve_lamports(d):
    """Extract SOL-side reserve from a dict, normalised to lamports.

    Prefers real reserve over virtual/liquidity figures.
    """
    if not isinstance(d, dict):
        return None
    best = None  # (priority, lamports)
    for k, v in d.items():
        lk = k.lower()
        if "token" in lk and "sol" not in lk:
            continue  # token-side reserve, not SOL side
        if "reserve" in lk:
            prio = 0 if "real" in lk else 2 if "virtual" in lk else 1
        elif "liquidity" in lk or "pool_sol" in lk or "sol_pool" in lk \
                or "sol_in_pool" in lk or "virtual_sol" in lk:
            prio = 3
        else:
            continue
        val = _num(v)
        if val is None or val <= 0:
            continue
        if "lamport" in lk:
            lamports = val
        elif "sol" in lk:
            lamports = val * SOL
        else:
            # Ambiguous unit: magnitude decides.
            lamports = val if val >= 1e7 else val * SOL
        if best is None or prio < best[0]:
            best = (prio, lamports)
    return best[1] if best else None


def _price(d):
    if not isinstance(d, dict):
        return None
    val = _get(d, ("price", "mark_price", "last_price", "mid_price",
                   "price_lamports", "price_sol", "mark"))
    if val is not None and val > 0:
        return val
    for k, v in d.items():
        lk = k.lower()
        if "pct" in lk or "percent" in lk or "change" in lk \
                or "entry" in lk or "avg" in lk:
            continue
        if "price" in lk or "sol_per_token" in lk or lk in ("mid", "last"):
            val = _num(v)
            if val is not None and val > 0:
                return val
    return None


def _side_of(d):
    if not isinstance(d, dict):
        return ""
    for k in ("is_buy", "buy"):
        if isinstance(d.get(k), bool):
            return "buy" if d[k] else "sell"
    if isinstance(d.get("is_sell"), bool):
        return "sell" if d["is_sell"] else "buy"
    for k in ("side", "type", "kind", "action", "direction",
              "trade_type", "event_type"):
        v = d.get(k)
        if isinstance(v, str):
            lv = v.lower()
            if "buy" in lv:
                return "buy"
            if "sell" in lv:
                return "sell"
    return ""


def _amount_sol(d):
    """Trade size in SOL from assorted field names, or 0."""
    if not isinstance(d, dict):
        return 0.0
    for k, v in d.items():
        lk = k.lower()
        val = _num(v)
        if val is None or val <= 0:
            continue
        if "lamport" in lk and ("quote" in lk or "amount" in lk
                                or "sol" in lk):
            return val / SOL
        if "sol" in lk and ("amount" in lk or "quote" in lk
                            or "volume" in lk or "value" in lk):
            return val / SOL if val >= 1e7 else val
    val = _get(d, ("amount", "quote", "volume"))
    if val:
        return val / SOL if val >= 1e7 else val
    return 0.0


def _walk(obj):
    """Yield every dict nested in obj."""
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v)


# ----------------------------------------------------------------------
# Bot
# ----------------------------------------------------------------------

class Bot:
    def __init__(self):
        self.rng = random.Random(0)
        self.capital = 10.0 * SOL
        self.cash = self.capital
        self.max_positions = 5
        self.buy_cap_bps = 100          # 1% of reserve
        self.fee_bps = FEE_BPS_DEFAULT
        self.fixed_fee = FIXED_FEE_LAMPORTS
        self.horizon = None             # total slots/batches if known
        self.batch_idx = 0
        self.order_counter = 0
        self.positions = {}             # mint -> dict
        self.pending = []               # submitted, not yet filled
        self.price_hist = {}            # mint -> deque of prices
        self.last_price = {}
        self.reserve = {}               # mint -> lamports (float)
        self.pressure = {}              # mint -> buy-pressure EMA (SOL)
        self.known_mints = set()        # every mint ever seen
        self.last_seen = {}             # mint -> last batch with data
        self.buys_placed = 0
        self.buys_after_quota = 0
        self.bought_coins = set()       # never re-enter the same coin
        self.last_buy_batch = -10 ** 9
        self.jitter = {}                # mint -> deterministic tie-break
        self.cooldown_until = {}
        self.roundtrip_coins = set()
        self.peak_equity = self.capital
        self.halted = False

    # ---------------- hello ----------------

    def on_hello(self, msg):
        seed = msg.get("seed")
        if seed is None and isinstance(msg.get("caps"), dict):
            seed = msg["caps"].get("seed")
        self.rng = random.Random(seed if seed is not None else 0)

        cap = _get(msg, ("capital_lamports",))
        if cap:
            self.capital = cap
        else:
            cap_sol = _get(msg, ("capital_sol", "capital", "starting_sol",
                                 "initial_sol", "balance_sol"))
            if cap_sol:
                self.capital = cap_sol * SOL if cap_sol < 1e6 else cap_sol
        self.cash = self.capital
        self.peak_equity = self.capital

        caps = msg.get("caps") if isinstance(msg.get("caps"), dict) else {}
        fees = msg.get("fees") if isinstance(msg.get("fees"), dict) else {}
        mp = _get(caps, ("max_positions", "max_open_positions")) or \
            _get(msg, ("max_positions",))
        if mp:
            self.max_positions = int(mp)
        cap_bps = _get(caps, ("max_buy_reserve_bps", "buy_cap_bps",
                              "max_reserve_bps"))
        if cap_bps:
            self.buy_cap_bps = cap_bps
        else:
            pct = _get(caps, ("max_buy_reserve_pct", "buy_cap_pct"))
            if pct:
                self.buy_cap_bps = pct * 100
        fee = _get(fees, ("fee_bps", "bps", "trade_fee_bps")) or \
            _get(msg, ("fee_bps",))
        if fee:
            self.fee_bps = fee
        fixed = _get(fees, ("fixed_fee_lamports", "per_order_lamports",
                            "fixed_lamports"))
        if fixed:
            self.fixed_fee = fixed
        for src in (msg, caps):
            hz = _get(src, ("total_slots", "horizon_slots", "horizon",
                            "max_slots", "num_slots", "slots",
                            "total_batches", "duration_slots"))
            if hz and hz > 10:
                self.horizon = int(hz)
                break

        universe = msg.get("universe") or msg.get("coins") or \
            msg.get("mints") or msg.get("tokens") or []
        self._ingest_market(universe, record_history=False)

    # ---------------- market data ----------------

    # Keys that are field names, never mint ids in a mapping.
    _FIELD_KEYS = {
        "type", "seq", "slot", "events", "marks", "fills", "account",
        "price", "reserve", "side", "amount", "mint", "symbol", "name",
        "capital", "caps", "fees", "seed", "universe", "coins",
        "positions", "cash", "balance", "status", "client_id",
        "timestamp", "time", "block", "height", "equity", "pnl",
        "trades", "prices", "updates", "tokens", "mints",
    }

    def _ingest_market(self, obj, record_history=True):
        """Update reserve/pressure/last price from events/marks/universe.

        Handles list-of-dicts, mapping mint -> info/price, [mint, price]
        pairs, bare mint strings, and nested pool/reserve dicts.
        Returns {mint: latest price seen in this call}.
        """
        records = []

        def is_mapping_entry(key, value):
            if not isinstance(key, str) or not key:
                return False
            if key.lower() in self._FIELD_KEYS:
                return False
            if isinstance(value, (int, float)) \
                    and not isinstance(value, bool):
                # Bare price mapping: mint keys are ids/symbols, not
                # snake_case field names like max_positions.
                return "_" not in key and len(key) >= 3
            if isinstance(value, dict):
                return any("price" in k.lower() or "reserve" in k.lower()
                           or "liquidity" in k.lower()
                           or "pool" in k.lower() for k in value)
            return False

        def collect(node):
            if isinstance(node, str):
                records.append((node, {}))
            elif isinstance(node, (list, tuple)):
                if len(node) >= 2 and isinstance(node[0], str) \
                        and isinstance(node[1], (int, float)):
                    records.append((node[0], {"price": node[1]}))
                else:
                    for value in node:
                        collect(value)
            elif isinstance(node, dict):
                mint = _mint_of(node)
                if mint is not None:
                    records.append((mint, node))
                for key, value in node.items():
                    if mint is None and is_mapping_entry(key, value):
                        records.append(
                            (key, value if isinstance(value, dict)
                             else {"price": value}))
                    elif isinstance(value, (dict, list)):
                        collect(value)

        collect(obj)
        latest = {}
        for mint, d in records:
            self.known_mints.add(mint)
            self.last_seen[mint] = self.batch_idx
            if mint not in self.jitter:
                self.jitter[mint] = self.rng.random() * 1e-4
            # Price/reserve may sit in a nested pool dict.
            for sub in _walk(d):
                sub_mint = _mint_of(sub)
                if sub_mint is not None and sub_mint != mint:
                    continue
                res = _reserve_lamports(sub)
                if res:
                    self.reserve[mint] = res
                price = _price(sub)
                if price and price > 0:
                    latest[mint] = price
            side = _side_of(d)
            if side:
                amt_sol = min(_amount_sol(d), 5.0)
                sign = 1.0 if side == "buy" else -1.0
                self.pressure[mint] = \
                    self.pressure.get(mint, 0.0) + sign * amt_sol
        if record_history:
            for mint, price in latest.items():
                self.last_price[mint] = price
                hist = self.price_hist.setdefault(mint, deque(maxlen=80))
                hist.append(price)
        else:
            for mint, price in latest.items():
                self.last_price.setdefault(mint, price)
        return latest

    # ---------------- fills / account ----------------

    def _on_fills(self, fills):
        for d in _walk(fills):
            mint = _mint_of(d)
            if mint is None:
                continue
            side = _side_of(d)
            status = str(d.get("status") or "filled").lower()
            client_id = d.get("client_id")
            # Drop the matching pending order either way.
            for i, p in enumerate(self.pending):
                if (client_id is not None and p["client_id"] == client_id) \
                        or (p["mint"] == mint and p["side"] == side):
                    del self.pending[i]
                    break
            if status in ("rejected", "failed", "cancelled", "canceled"):
                if mint in self.positions:
                    self.positions[mint]["exiting"] = False
                continue
            tokens = _get(d, ("token_amount", "tokens", "amount_tokens",
                              "filled_token_amount", "tokens_received",
                              "amount_out", "token_quantity", "quantity"))
            quote = _get(d, ("quote_lamports", "sol_lamports",
                             "filled_quote_lamports", "proceeds_lamports",
                             "amount_in_lamports"))
            if quote is None:
                q_sol = _get(d, ("quote_sol", "sol", "amount_sol",
                                 "sol_amount", "quote_amount"))
                if q_sol is not None:
                    quote = q_sol if q_sol >= 1e7 else q_sol * SOL
            price = _price(d)
            if "buy" in side:
                pos = self.positions.setdefault(mint, self._new_pos(mint))
                if tokens:
                    pos["tokens"] += tokens
                if quote:
                    pos["cost"] += quote
                    self.cash -= quote
                if price and price > 0:
                    # Fill price supersedes the submission-time mark.
                    pos["entry_price"] = price
                    if pos.get("peak_price") is None or \
                            price > pos["peak_price"]:
                        pos["peak_price"] = price
            elif "sell" in side:
                pos = self.positions.get(mint)
                if quote:
                    self.cash += quote
                if pos is not None:
                    if tokens:
                        pos["tokens"] -= tokens
                    if quote:
                        pos["proceeds"] += quote
                    if pos["tokens"] <= max(1.0, 0.001 * pos.get("tokens0", 0)):
                        self._close_position(mint)

    def _new_pos(self, mint):
        return {
            "tokens": 0.0,
            "tokens0": 0.0,
            "cost": 0.0,
            "proceeds": 0.0,
            "entry_batch": self.batch_idx,
            "entry_price": self.last_price.get(mint),
            "peak_price": self.last_price.get(mint),
            "reserve_entry": self.reserve.get(mint),
            "exiting": False,
            "exit_batch": -10 ** 9,
        }

    def _close_position(self, mint):
        pos = self.positions.pop(mint, None)
        if pos is None:
            return
        if pos["cost"] >= 0.01 * SOL and pos["proceeds"] >= 0.01 * SOL:
            self.roundtrip_coins.add(mint)
        # Long per-coin cooldown: re-trading the same coin over and
        # over is how fees compound.  Losers wait even longer.
        wait = 80 if pos["proceeds"] < pos["cost"] else 60
        self.cooldown_until[mint] = self.batch_idx + wait

    def _on_account(self, account):
        if not isinstance(account, dict):
            return
        cash = _get(account, ("cash_lamports", "sol_lamports",
                              "balance_lamports", "available_lamports"))
        if cash is None:
            cash_sol = _get(account, ("cash_sol", "sol", "balance_sol",
                                      "cash", "balance"))
            if cash_sol is not None:
                cash = cash_sol * SOL if cash_sol < 1e6 else cash_sol
        if cash is not None:
            self.cash = cash
        positions = account.get("positions")
        if positions is None:
            positions = account.get("holdings")
        if positions is None:
            return
        seen = set()
        items = []
        if isinstance(positions, dict):
            for mint, info in positions.items():
                if isinstance(info, dict):
                    info = dict(info)
                    info.setdefault("mint", mint)
                    items.append(info)
                else:
                    items.append({"mint": mint, "token_amount": info})
        elif isinstance(positions, list):
            items = positions
        for d in items:
            if not isinstance(d, dict):
                continue
            mint = _mint_of(d)
            if mint is None:
                continue
            tokens = _get(d, ("token_amount", "tokens", "amount",
                              "balance", "quantity", "token_quantity",
                              "token_balance"))
            if tokens is None or tokens <= 0:
                continue
            seen.add(mint)
            pos = self.positions.get(mint)
            if pos is None:
                pos = self._new_pos(mint)
                self.positions[mint] = pos
            pos["tokens"] = tokens
            pos["tokens0"] = max(pos.get("tokens0", 0.0), tokens)
            cost = _get(d, ("cost_lamports", "cost_basis_lamports"))
            if cost:
                pos["cost"] = max(pos["cost"], cost)
            entry = _get(d, ("entry_price", "avg_price", "average_price"))
            if entry and entry > 0 and not pos.get("entry_price"):
                pos["entry_price"] = entry
        # Tracked positions the account no longer shows (and that are
        # not merely awaiting a buy fill) have been closed.
        pending_buys = {p["mint"] for p in self.pending
                        if p["side"] == "buy"}
        for mint in list(self.positions):
            if mint not in seen and mint not in pending_buys:
                pos = self.positions[mint]
                if pos.get("exiting"):
                    # Estimate proceeds at the last mark for quota
                    # bookkeeping if no fill record arrived.
                    if pos["proceeds"] <= 0 and pos["cost"] > 0:
                        price = self.last_price.get(mint)
                        entry = pos.get("entry_price")
                        if price and entry:
                            pos["proceeds"] = pos["cost"] * price / entry
                    self._close_position(mint)
                elif self.batch_idx - pos["entry_batch"] > 4:
                    # Vanished without our sell: treat as closed.
                    self._close_position(mint)

    # ---------------- strategy ----------------

    def _returns(self, mint):
        hist = self.price_hist.get(mint)
        if not hist or len(hist) < 2:
            return None
        h = list(hist)
        price = h[-1]

        def ret(k):
            return price / h[-1 - k] - 1.0 if len(h) > k else None

        rets = [h[i] / h[i - 1] - 1.0 for i in range(max(1, len(h) - 20),
                                                      len(h)) if h[i - 1] > 0]
        vol = 0.0
        if len(rets) >= 3:
            mean = sum(rets) / len(rets)
            vol = math.sqrt(sum((r - mean) ** 2 for r in rets) / len(rets))
        peak10 = max(h[-10:])
        return {
            "price": price,
            "r1": ret(1),
            "r3": ret(3),
            "r9": ret(9),
            "r24": ret(24),
            "vol": vol,
            "off_peak": price / peak10 - 1.0 if peak10 > 0 else 0.0,
        }

    def _equity(self):
        total = self.cash
        for mint, pos in self.positions.items():
            price = self.last_price.get(mint)
            entry = pos.get("entry_price")
            if price and entry and pos["cost"] > 0:
                total += pos["cost"] * price / entry
            else:
                total += pos["cost"]
        return total

    # Round-trip quota target: 20 required, farm only to 22 for a
    # small safety buffer, then stop fallback trading entirely.
    QUOTA = 22

    def _quota_progress(self):
        fresh_open = sum(1 for m in self.positions
                         if m not in self.roundtrip_coins)
        return len(self.roundtrip_coins) + fresh_open

    def _behind_pace(self):
        done = self._quota_progress()
        if done >= self.QUOTA:
            return False
        if self.horizon:
            expected = self.QUOTA * self.batch_idx / self.horizon
            return done < expected
        if self.batch_idx > 80:
            return len(self.roundtrip_coins) < 12
        if self.batch_idx > 40:
            return len(self.roundtrip_coins) < 6
        if self.batch_idx > 20:
            return len(self.roundtrip_coins) < 3
        return False

    def _exit_orders(self, endgame):
        orders = []
        for mint in sorted(self.positions):
            if not _valid_mint(mint):
                continue
            pos = self.positions[mint]
            if pos.get("exiting") and \
                    self.batch_idx - pos.get("exit_batch", 0) < 6:
                continue
            price = self.last_price.get(mint)
            entry = pos.get("entry_price")
            if price and (pos.get("peak_price") is None or
                          price > pos["peak_price"]):
                pos["peak_price"] = price
            ret = price / entry - 1.0 if price and entry else 0.0
            peak_ret = (pos["peak_price"] / entry - 1.0
                        if pos.get("peak_price") and entry else ret)
            age = self.batch_idx - pos["entry_batch"]
            if age <= 2 and pos["tokens"] <= 0:
                continue  # buy fill still in flight (latency 2 slots)
            reserve = self.reserve.get(mint)
            reserve_entry = pos.get("reserve_entry")
            reserve_drop = (reserve / reserve_entry - 1.0
                            if reserve and reserve_entry else 0.0)
            info = self._returns(mint)
            r3 = 0.0
            if info:
                r3 = info["r3"] if info["r3"] is not None else \
                    (info["r1"] or 0.0)

            sell = False
            urgent = False
            if endgame or self.halted:
                sell = True
            elif reserve_drop < -0.35 or (reserve and reserve < 1.5 * SOL):
                sell = urgent = True          # liquidity drying up
            elif ret <= (-0.06 if pos.get("tier", 1) >= 2 else -0.12):
                sell = urgent = True          # stop-loss (wide for
                                              # momentum trades: fees
                                              # punish tight stops;
                                              # tighter for quota trades)
            elif pos.get("tier", 1) >= 2 and ret >= 0.03 and age >= 3:
                sell = True                   # quota trade: lock a win
                                              # that covers round-trip fees
            elif ret >= 0.40:
                sell = True                   # take profit
            elif peak_ret >= 0.10 and ret <= peak_ret - 0.05:
                sell = True                   # trailing stop: lock wins
            elif r3 < -0.15 and age >= 8:
                sell = urgent = True          # momentum reversal
            elif not entry and age >= 15:
                sell = True                   # blind entry: cycle out
            elif pos.get("tier", 1) >= 2 and age >= 20 and ret < 0.02:
                sell = True                   # quota trade: recycle
            elif age >= 60 and ret < 0.03:
                sell = True                   # time stop (long hold so
                                              # trends can cover fees)
            elif age >= 140 and not (ret > 0.15 and r3 > 0):
                sell = True                   # recycle capital / quota
            if not sell:
                continue

            tokens = pos["tokens"]
            if tokens <= 0 and entry and pos["cost"] > 0:
                # Estimate from cost basis; haircut to stay within
                # the actual balance.  (entry_price is lamports per
                # token unit when it came from a fill/mark in those
                # units; account/fill token amounts override this.)
                tokens = pos["cost"] / entry * 0.98
            if tokens <= 0:
                continue
            self.order_counter += 1
            client_id = "c%d" % self.order_counter
            orders.append({
                "side": "sell",
                "client_id": client_id,
                "mint": mint,
                "token_amount": str(int(tokens)),
                "max_slippage_bps": 1000 if urgent else 500,
            })
            pos["exiting"] = True
            pos["exit_batch"] = self.batch_idx
            self.pending.append({"mint": mint, "side": "sell",
                                 "client_id": client_id,
                                 "batch": self.batch_idx})
        return orders

    def _entry_orders(self, endgame, drawdown):
        if endgame or self.halted:
            return []
        pending_buys = {p["mint"] for p in self.pending
                        if p["side"] == "buy"}
        behind = self._behind_pace()
        quota_met = self._quota_progress() >= self.QUOTA
        # Trade-frequency budget: at most one buy per batch, and a
        # minimum spacing between buy batches (2 while farming the
        # quota, 8 afterwards).  Overtrading is what let fees eat
        # the account: hundreds of round trips at 250 bps round-trip
        # cost need a large edge just to break even.
        spacing = 20 if quota_met else 2
        if self.batch_idx - self.last_buy_batch < spacing:
            return []
        if quota_met and self.buys_after_quota >= 12:
            return []                     # hard post-quota trade budget
        # After the quota, run at most 2 concurrent positions and
        # otherwise sit in cash.
        position_cap = min(self.max_positions, 2) if quota_met \
            else self.max_positions
        # Provisional positions already count pending buys.
        slots = position_cap - len(self.positions) \
            - len(pending_buys - set(self.positions))
        if slots <= 0:
            return []
        # Fallback tiers unlock early if nothing has traded yet, and
        # whenever round-trip progress is behind pace.  This is the
        # guard against a silent zero-order run on an unfamiliar
        # event stream (small real reserves, tiny per-slot moves,
        # sparse marks).  They exist only to reach the quota; once
        # progress (completed + open fresh coins) hits the target,
        # fallback trading stops entirely.
        tier2_open = not quota_met and (behind or self.batch_idx >= 25
                                        or (self.buys_placed == 0
                                            and self.batch_idx >= 12))
        frac = self.batch_idx / self.horizon if self.horizon else 0.0
        tier3_open = not quota_met and (behind and self.batch_idx >= 40
                                        or frac > 0.30
                                        or (self.buys_placed == 0
                                            and self.batch_idx >= 20))
        max_buys = 1

        # One buy per coin, ever -- unless the universe is so small
        # that repeats are needed just to reach the quota.
        fresh_available = sum(
            1 for m in self.known_mints
            if _valid_mint(m) and m not in self.bought_coins)
        quota_remaining = max(0, self.QUOTA - self._quota_progress())
        repeat_allowed = fresh_available <= quota_remaining + 2

        candidates = []  # (tier, score, mint, reserve_sol or None)
        for mint in sorted(self.known_mints | set(self.price_hist)):
            if not _valid_mint(mint):
                continue
            if mint in self.bought_coins and not repeat_allowed:
                continue
            if mint in self.positions or mint in pending_buys:
                continue
            if self.batch_idx < self.cooldown_until.get(mint, -1):
                continue
            reserve = self.reserve.get(mint)
            reserve_sol = reserve / SOL if reserve else None
            info = self._returns(mint)
            if info is not None:
                r_short = info["r3"] if info["r3"] is not None \
                    else (info["r1"] or 0.0)
                r_med = info["r9"] if info["r9"] is not None else r_short
                r_long = info["r24"] if info["r24"] is not None else r_med
                off_peak = info["off_peak"]
                vol = info["vol"]
            else:
                r_short = r_med = r_long = 0.0
                off_peak = 0.0
                vol = 0.0
            pressure = self.pressure.get(mint, 0.0)
            score = (2.0 * r_short + r_med + 0.5 * r_long
                     + 0.02 * max(-5.0, min(5.0, pressure))
                     - 0.5 * vol
                     + self.jitter.get(mint, 0.0))
            if reserve_sol:
                score += min(reserve_sol, 50.0) * 0.0005
            if self.last_seen.get(mint, -99) >= self.batch_idx - 2:
                score += 0.01                 # recently active
            if not quota_met and mint not in self.roundtrip_coins:
                score += 0.05                 # prefer fresh coins

            tier = None
            breakout = r_short >= 0.04 and off_peak >= -0.04
            pullback = -0.03 <= r_short <= 0.01 and off_peak <= -0.03
            if info is not None and reserve_sol is not None \
                    and reserve_sol >= 8 and r_med >= 0.08 \
                    and r_long >= 0.10 and r_short <= 0.35 \
                    and off_peak >= -0.12 and vol <= 0.20 \
                    and pressure > 0 and score >= 0.12 \
                    and (breakout or pullback):
                tier = 1                      # only the strongest
                                              # signals: powerful trend
                                              # either breaking out or
                                              # dipping within the trend,
                                              # with real buy pressure.
                                              # Everything else: cash.
            elif tier2_open and (reserve_sol is None
                                 or reserve_sol >= 2.2) \
                    and r_short >= -0.01 and off_peak >= -0.20 \
                    and vol <= 0.60 and r_short <= 0.80:
                tier = 2                      # mild / unknown setup
            elif tier3_open and (reserve_sol is None
                                 or reserve_sol >= 2.2) \
                    and r_short >= -0.05:
                tier = 3                      # quota-farming entry
            if tier is not None:
                candidates.append((tier, score, mint, reserve_sol))

        candidates.sort(key=lambda x: (x[0], -x[1], x[2]))
        orders = []
        cash_sol = self.cash / SOL
        for tier, score, mint, reserve_sol in candidates:
            if len(orders) >= max_buys:
                break
            if tier == 1:
                base = 0.30
            else:
                # Quota farming at the minimum size that safely
                # clears the 0.01 SOL round-trip threshold on both
                # legs even after fees and a moderate loss.
                base = 0.02
            if drawdown > 0.20:
                base *= 0.5
            if reserve_sol is not None:
                cap_sol = reserve_sol * (self.buy_cap_bps / 10000.0) * 0.9
            else:
                # Reserve unknown: keep the trade tiny so the 1% cap
                # is respected unless the pool is under ~2 SOL.
                cap_sol = 0.02
            size_sol = min(base, cap_sol, cash_sol * 0.25,
                           self.capital / SOL * 0.05)
            if size_sol < 0.015:
                continue
            if cash_sol - size_sol < 0.10:    # keep a fee buffer
                continue
            quote = int(size_sol * SOL)
            self.order_counter += 1
            client_id = "c%d" % self.order_counter
            orders.append({
                "side": "buy",
                "client_id": client_id,
                "mint": mint,
                "quote_lamports": str(quote),
                "max_slippage_bps": 300,
            })
            cash_sol -= size_sol
            self.buys_placed += 1
            if quota_met:
                self.buys_after_quota += 1
            self.bought_coins.add(mint)
            self.last_buy_batch = self.batch_idx
            self.pending.append({"mint": mint, "side": "buy",
                                 "client_id": client_id,
                                 "batch": self.batch_idx})
            # Provisional position so exits/quota logic can track it
            # even before the fill/account update arrives.
            pos = self._new_pos(mint)
            pos["cost"] = float(quote)
            pos["tier"] = tier
            self.positions[mint] = pos
        return orders

    # ---------------- batch ----------------

    def on_batch(self, msg):
        self.batch_idx += 1
        # Decay buy-pressure memory, then ingest this batch.
        for mint in list(self.pressure):
            self.pressure[mint] *= 0.7
            if abs(self.pressure[mint]) < 1e-9:
                del self.pressure[mint]
        # Ingest everything except account/fills: events, marks, and
        # any universe/trades/prices updates under other key names.
        rest = {k: v for k, v in msg.items()
                if k not in ("account", "fills", "type", "seq", "slot")}
        self._ingest_market(rest)
        if msg.get("fills"):
            self._on_fills(msg["fills"])
        if msg.get("account") is not None:
            self._on_account(msg["account"])
        # Expire stale pending records (fills may simply not be sent).
        self.pending = [p for p in self.pending
                        if self.batch_idx - p["batch"] <= 8]

        equity = self._equity()
        if equity > self.peak_equity:
            self.peak_equity = equity
        drawdown = (1.0 - equity / self.peak_equity
                    if self.peak_equity > 0 else 0.0)
        if drawdown > 0.45:
            self.halted = True

        endgame = False
        if self.horizon:
            frac = self.batch_idx / self.horizon
            if frac > 0.95:
                endgame = True
            elif frac > 0.85 and len(self.roundtrip_coins) >= 20:
                endgame = True

        orders = self._exit_orders(endgame)
        orders += self._entry_orders(endgame, drawdown)
        seq = msg.get("seq", msg.get("slot", self.batch_idx))
        return {"type": "reply", "seq": seq, "orders": orders}


def main():
    bot = Bot()
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if not isinstance(msg, dict):
            continue
        mtype = str(msg.get("type") or msg.get("kind") or "").lower()
        try:
            if mtype == "hello":
                bot.on_hello(msg)
            elif mtype == "done":
                break
            elif mtype == "batch" or "seq" in msg or "slot" in msg or \
                    "events" in msg or "marks" in msg:
                reply = bot.on_batch(msg)
                out.write(json.dumps(reply) + "\n")
                out.flush()
        except Exception as exc:  # never die mid-run; answer empty
            print("bot error: %r" % (exc,), file=sys.stderr)
            if mtype == "batch" or "seq" in msg:
                seq = msg.get("seq", msg.get("slot", bot.batch_idx))
                out.write(json.dumps(
                    {"type": "reply", "seq": seq, "orders": []}) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
