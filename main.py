#!/usr/bin/env python3
"""Pump.fun Paper Sprint strategy bot (stdin/stdout NDJSON).

Protocol: harness sends `hello` (seed/universe/capital/caps/fees),
then per-slot `batch` messages (events/marks/fills/account), finally
`done`.  Each batch is answered with one line
{"type": "orders", "seq": <seq>, "orders": [...]}.

Strategy, in brief:
  * Fees (~125 bps/side + fixed) kill small high-frequency trades, so
    entries require real buy-side momentum: positive short/medium
    price returns, buy-pressure from events, and enough SOL reserve
    that the 1%-of-reserve buy cap still allows a meaningful size.
  * Position size is a few tenths of a SOL (capital is 10 SOL, at
    most 5 positions), always <= 0.9% of the coin's reserve.
  * Exits: stop-loss, trailing stop after a good run, take-profit,
    time stop, momentum reversal, and immediate exit when reserve
    (liquidity) collapses.
  * At least 20 distinct coins must complete a >= 0.01 SOL round
    trip: new coins are preferred until that quota is safely met,
    entry filters relax if progress falls behind the horizon pace,
    and everything is sold near the end of the horizon.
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

SOL = 1_000_000_000
FEE_BPS_DEFAULT = 125
FIXED_FEE_LAMPORTS = 105_000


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
    for k in ("mint", "id", "coin", "token", "symbol", "address"):
        v = d.get(k)
        if isinstance(v, str) and v:
            return v
    return None


def _reserve_lamports(d):
    """Extract SOL-side reserve from a dict, normalised to lamports."""
    if not isinstance(d, dict):
        return None
    for k, v in d.items():
        lk = k.lower()
        if "reserve" not in lk and "liquidity" not in lk:
            continue
        if "token" in lk:  # token-side reserve, not SOL side
            continue
        val = _num(v)
        if val is None or val <= 0:
            continue
        if "lamport" in lk:
            return val
        if "sol" in lk:
            return val * SOL
        # Ambiguous unit: magnitude decides (reserves are >= ~1 SOL
        # in SOL units, or >= 1e9 in lamports).
        return val if val >= 1e7 else val * SOL
    return None


def _price(d):
    return _get(d, ("price", "mark_price", "last_price", "mid_price",
                    "price_lamports", "price_sol", "mark", "value"))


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

    def _ingest_market(self, obj, record_history=True):
        """Update reserve/pressure/last price from events/marks/universe.

        Returns {mint: latest price seen in this call}.
        """
        latest = {}
        for d in _walk(obj):
            mint = _mint_of(d)
            if mint is None:
                continue
            if mint not in self.jitter:
                self.jitter[mint] = self.rng.random() * 1e-4
            res = _reserve_lamports(d)
            if res:
                self.reserve[mint] = res
            price = _price(d)
            if price and price > 0:
                latest[mint] = price
            # Buy/sell pressure from trade-like events.
            side = str(d.get("side") or d.get("type") or
                       d.get("kind") or "").lower()
            if "buy" in side or "sell" in side:
                amt = _get(d, ("quote_lamports", "amount_lamports",
                               "sol_lamports"))
                if amt is not None:
                    amt_sol = amt / SOL
                else:
                    amt_sol = _get(d, ("amount_sol", "sol", "quote_sol",
                                       "volume_sol", "amount")) or 0.0
                    if amt_sol >= 1e7:      # was lamports after all
                        amt_sol /= SOL
                amt_sol = min(amt_sol, 5.0)
                sign = 1.0 if "buy" in side else -1.0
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
            side = str(d.get("side") or d.get("type") or "").lower()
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
                              "filled_token_amount"))
            quote = _get(d, ("quote_lamports", "sol_lamports",
                             "filled_quote_lamports"))
            if quote is None:
                q_sol = _get(d, ("quote_sol", "sol", "amount_sol"))
                quote = q_sol * SOL if q_sol is not None else None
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
        # Brief cooldown after a losing exit; winners may re-enter.
        if pos["proceeds"] < pos["cost"]:
            self.cooldown_until[mint] = self.batch_idx + 15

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
                              "balance", "quantity"))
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
        if not hist or len(hist) < 3:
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

    def _behind_pace(self):
        done = len(self.roundtrip_coins) + len(self.positions)
        if done >= 25:
            return False
        if self.horizon:
            expected = 25.0 * self.batch_idx / self.horizon
            return done < expected
        if self.batch_idx > 300:
            return len(self.roundtrip_coins) < 20
        if self.batch_idx > 150:
            return len(self.roundtrip_coins) < 10
        return False

    def _exit_orders(self, endgame):
        orders = []
        for mint in sorted(self.positions):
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
            r3 = info["r3"] if info and info["r3"] is not None else 0.0

            sell = False
            urgent = False
            if endgame or self.halted:
                sell = True
            elif reserve_drop < -0.35 or (reserve and reserve < 3 * SOL):
                sell = urgent = True          # liquidity drying up
            elif ret <= -0.07:
                sell = urgent = True          # stop-loss
            elif ret >= 0.40:
                sell = True                   # take profit
            elif peak_ret >= 0.10 and ret <= peak_ret - 0.05:
                sell = True                   # trailing stop
            elif r3 < -0.08 and age >= 3:
                sell = urgent = True          # momentum reversal
            elif age >= 45 and ret < 0.03:
                sell = True                   # time stop
            elif age >= 80 and not (ret > 0.15 and r3 > 0):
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
        # Provisional positions already count pending buys.
        slots = self.max_positions - len(self.positions) \
            - len(pending_buys - set(self.positions))
        if slots <= 0:
            return []
        behind = self._behind_pace()
        quota_met = len(self.roundtrip_coins) >= 25
        max_buys = slots if behind else min(slots, 3)

        candidates = []
        for mint in sorted(self.price_hist):
            if mint in self.positions or mint in pending_buys:
                continue
            if self.batch_idx < self.cooldown_until.get(mint, -1):
                continue
            reserve = self.reserve.get(mint)
            if not reserve:
                continue
            reserve_sol = reserve / SOL
            info = self._returns(mint)
            if info is None or info["r3"] is None:
                continue
            r3 = info["r3"]
            r9 = info["r9"] if info["r9"] is not None else r3
            r24 = info["r24"] if info["r24"] is not None else r9
            pressure = self.pressure.get(mint, 0.0)

            if behind:
                if reserve_sol < 5.5 or r3 <= 0 or r9 < -0.01:
                    continue
            else:
                if reserve_sol < 8 or r3 < 0.01 or r9 < 0.02:
                    continue
                if pressure < -0.5:
                    continue
            if r3 > 0.35 or r24 > 0.80:      # parabolic: exhaustion
                continue
            if info["off_peak"] < -0.08:      # already dumping
                continue
            if info["vol"] > 0.30:           # too erratic
                continue
            score = (2.0 * r3 + r9 + 0.5 * r24
                     + 0.02 * max(-5.0, min(5.0, pressure))
                     - 0.5 * info["vol"]
                     + self.jitter.get(mint, 0.0))
            if not quota_met and mint not in self.roundtrip_coins:
                score += 0.05                 # prefer fresh coins
            candidates.append((score, mint, reserve_sol))

        candidates.sort(key=lambda x: (-x[0], x[1]))
        orders = []
        cash_sol = self.cash / SOL
        for score, mint, reserve_sol in candidates:
            if len(orders) >= max_buys:
                break
            base = 0.12 if behind else 0.30
            if score > 0.25:
                base = 0.45
            if drawdown > 0.20:
                base *= 0.5
            cap_sol = reserve_sol * (self.buy_cap_bps / 10000.0) * 0.9
            size_sol = min(base, cap_sol, cash_sol * 0.25,
                           self.capital / SOL * 0.05)
            if size_sol < 0.03:
                continue
            if cash_sol - size_sol < 0.20:    # keep a fee buffer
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
            self.pending.append({"mint": mint, "side": "buy",
                                 "client_id": client_id,
                                 "batch": self.batch_idx})
            # Provisional position so exits/quota logic can track it
            # even before the fill/account update arrives.
            pos = self._new_pos(mint)
            pos["cost"] = float(quote)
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
        if "events" in msg or "marks" in msg:
            self._ingest_market(msg.get("events") or [])
            self._ingest_market(msg.get("marks") or [])
        else:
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
        return {"type": "orders", "seq": seq, "orders": orders}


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
                    {"type": "orders", "seq": seq, "orders": []}) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
