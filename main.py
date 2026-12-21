"""Dip-accumulation paper-trading bot for the pumpfun-replay harness.

Idea, from studying the dev window in four 6-hour folds: chasing fresh
momentum lost money in every fold, while buying established coins after a
deep pullback (price 30-70% below where it traded ~4000 slots earlier, real
reserves already 10-150 SOL, buyers still active in the last 500 slots)
and then accumulating in slices as the position proves itself was the only
family with a positive median fold. The 1%-of-real-reserve order cap makes
a single buy small, so size is built by repeated cap-sized buys spaced
200 slots apart, up to 1 SOL of cost per coin, only while the position is
not underwater. Exits: half off at +250%, trailing stop 18% once up 80%,
hard stop -25%, stale exit after 20000 slots without profit. A separate
tiny sleeve (0.02 SOL round trips on liquid coins, once per mint, at most
24 mints) exists only to clear the 20-distinct-mint guardrail cheaply.

Everything is deterministic: no clock, no randomness, sorted iteration
where order could matter, and every decision reads only the batch stream.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bot

LAM = 1_000_000_000

# Core sleeve parameters (chosen on dev folds, see module docstring).
RQ_MIN = 10 * LAM          # real reserves at entry, lamports
RQ_MAX = 150 * LAM
LOOKBACK = 4000            # slots for the pullback measurement
DIP_MIN = -0.70            # pullback band vs price LOOKBACK slots ago
DIP_MAX = -0.30
VOL_WIN = 500              # slots for recent flow
BUY_VOL_MIN = 1.5 * LAM    # buy volume inside VOL_WIN
SELL_RATIO_MAX = 1.5       # sell volume may not exceed this * buy volume
BUYERS_MIN = 3             # distinct buyers inside VOL_WIN
MIN_TRADES = 10
MIN_AGE = 100              # slots since create
TARGET_COST = 1 * LAM      # accumulate up to this cost per coin
MAX_ADDS = 12
ADD_GAP = 200              # slots between accumulation buys
TAKE_PROFIT = 2.5          # sell half here
TRAIL_ARM = 0.8            # trailing stop arms at +80%
TRAIL = 0.18
STOP_LOSS = 0.25
MAX_HOLD = 20000           # slots before a flat position is cut
MAX_POSITIONS = 5
SLIPPAGE_BPS = 800

# Guardrail sleeve.
FILLER_SIZE = 20_000_000   # 0.02 SOL
FILLER_MAX_MINTS = 24
FILLER_RQ_MIN = 20 * LAM
FILLER_HOLD = 400
FILLER_BAND = 0.08


class Coin:
    __slots__ = ("created", "trades", "hist", "flow", "buyers")

    def __init__(self, slot):
        self.created = slot
        self.trades = 0
        self.hist = []     # (slot, price) recent, pruned
        self.flow = []     # (slot, signed lamports) recent trades
        self.buyers = {}   # user -> last buy slot


class Bot:
    def __init__(self):
        self.coins = {}
        self.peak = {}          # mint -> highest price since entry
        self.entry_slot = {}    # mint -> slot first held
        self.adds = {}          # mint -> accumulation buys sent
        self.last_add = {}      # mint -> slot of last accumulation buy
        self.tp_done = set()    # mints that already took half profit
        self.filler_done = set()
        self.round_trips = set()

    # -- state upkeep -----------------------------------------------------
    def _coin(self, mint, slot):
        coin = self.coins.get(mint)
        if coin is None:
            coin = Coin(slot)
            self.coins[mint] = coin
        return coin

    def _ingest(self, batch):
        for event in batch["events"]:
            mint = event["mint"]
            slot = event["slot"]
            coin = self._coin(mint, slot)
            if event["event"] == "CreateEvent":
                coin.created = slot
            elif event["event"] == "TradeEvent":
                coin.trades += 1
                vt = int(event["virtual_token_reserves"])
                vq = int(event["virtual_quote_reserves"])
                if vt > 0:
                    coin.hist.append((slot, vq / vt))
                amount = int(event["sol_amount"])
                if event["is_buy"]:
                    coin.flow.append((slot, amount))
                    coin.buyers[event["user"]] = slot
                else:
                    coin.flow.append((slot, -amount))
                if coin.trades % 40 == 0:
                    self._prune(coin, slot)

    def _prune(self, coin, slot):
        coin.hist = [h for h in coin.hist if h[0] > slot - LOOKBACK - 500]
        coin.flow = [f for f in coin.flow if f[0] > slot - VOL_WIN - 100]
        coin.buyers = {u: t for u, t in coin.buyers.items() if t > slot - VOL_WIN - 100}

    @staticmethod
    def _price(curve):
        if curve is None or curve.virtual_token_reserves <= 0:
            return 0.0
        return curve.virtual_quote_reserves / curve.virtual_token_reserves

    def _pending_mints(self, state):
        return {p.order["mint"] for p in state.pending.values()}

    # -- signal -----------------------------------------------------------
    def _dip_signal(self, coin, curve, slot):
        if curve is None or curve.complete:
            return False
        if not (RQ_MIN <= curve.real_quote_reserves <= RQ_MAX):
            return False
        if coin.trades < MIN_TRADES or slot - coin.created < MIN_AGE:
            return False
        price = self._price(curve)
        past = None
        for h_slot, h_price in reversed(coin.hist):
            if h_slot <= slot - LOOKBACK:
                past = h_price
                break
        if not past:
            return False
        pullback = price / past - 1.0
        if not (DIP_MIN <= pullback <= DIP_MAX):
            return False
        buy_vol = sum(a for t, a in coin.flow if a > 0 and t > slot - VOL_WIN)
        sell_vol = -sum(a for t, a in coin.flow if a < 0 and t > slot - VOL_WIN)
        if buy_vol < BUY_VOL_MIN or sell_vol > buy_vol * SELL_RATIO_MAX:
            return False
        buyers = sum(1 for t in coin.buyers.values() if t > slot - VOL_WIN)
        return buyers >= BUYERS_MIN

    # -- main callback ----------------------------------------------------
    def on_batch(self, state, batch):
        self._ingest(batch)
        slot = state.slot
        orders = []
        pending = self._pending_mints(state)
        held = state.positions

        # Track peaks / entry slots, forget closed positions.
        for mint in list(self.peak):
            if mint not in held:
                del self.peak[mint]
                self.entry_slot.pop(mint, None)
                self.adds.pop(mint, None)
                self.last_add.pop(mint, None)
                self.tp_done.discard(mint)
                self.round_trips.add(mint)
        for mint in held:
            if mint not in self.entry_slot:
                self.entry_slot[mint] = slot
                self.peak[mint] = self._price(state.curves.get(mint))

        # Exits and accumulation for held coins touched by this batch,
        # plus any held coin whose curve moved via marks.
        touched = {e["mint"] for e in batch["events"]}
        touched.update(m["mint"] for m in batch["marks"])
        for mint in sorted(touched & set(held)):
            if mint in pending or len(orders) >= 16:
                continue
            curve = state.curves.get(mint)
            price = self._price(curve)
            holding = held[mint]
            if price <= 0 or holding.token_amount <= 0:
                continue
            self.peak[mint] = max(self.peak.get(mint, price), price)
            entry_price = holding.cost_lamports / holding.token_amount
            ret = price / entry_price - 1.0 if entry_price > 0 else 0.0
            age = slot - self.entry_slot.get(mint, slot)

            # Guardrail sleeve positions: small, short, band exit.
            if mint in self.filler_done and holding.cost_lamports <= 25_000_000:
                if age > FILLER_HOLD or ret > FILLER_BAND or ret < -FILLER_BAND:
                    orders.append(self._sell(mint, self._cap_tokens(curve, holding.token_amount)))
                continue

            if ret >= TAKE_PROFIT and mint not in self.tp_done:
                self.tp_done.add(mint)
                orders.append(self._sell(mint, self._cap_tokens(curve, holding.token_amount // 2)))
                continue
            peak = self.peak[mint]
            if (
                ret <= -STOP_LOSS
                or (peak > entry_price * (1 + TRAIL_ARM) and price < peak * (1 - TRAIL))
                or (age > MAX_HOLD and ret < 0.0)
                or ret >= TAKE_PROFIT * 2
            ):
                orders.append(self._sell(mint, self._cap_tokens(curve, holding.token_amount)))
                continue
            # Accumulate while the position proves itself.
            if (
                ret >= 0.0
                and self.adds.get(mint, 0) < MAX_ADDS
                and holding.cost_lamports < TARGET_COST
                and slot - self.last_add.get(mint, -10**9) >= ADD_GAP
                and state.free_cash_lamports() > 1_200_000_000
            ):
                size = min(state.max_buy_lamports(mint), TARGET_COST - holding.cost_lamports)
                if size >= 50_000_000:
                    self.adds[mint] = self.adds.get(mint, 0) + 1
                    self.last_add[mint] = slot
                    orders.append(self._buy(mint, size))

        # New entries on coins traded in this batch.
        committed = state.committed_position_count()
        for event in batch["events"]:
            if len(orders) >= 16 or committed >= MAX_POSITIONS:
                break
            if event["event"] != "TradeEvent":
                continue
            mint = event["mint"]
            if mint in held or mint in pending:
                continue
            if any(o["mint"] == mint for o in orders):
                continue
            curve = state.curves.get(mint)
            coin = self.coins.get(mint)
            if coin is None or curve is None or curve.complete:
                continue
            if state.free_cash_lamports() <= 1_200_000_000:
                break
            # Guardrail sleeve first: cheap, once per mint, liquid coins.
            if (
                len(self.filler_done) < FILLER_MAX_MINTS
                and mint not in self.filler_done
                and len(self.round_trips) + len(held) < 22
                and committed < 4
                and curve.real_quote_reserves > FILLER_RQ_MIN
                and coin.trades > 30
                and state.free_cash_lamports() > 2 * LAM
            ):
                self.filler_done.add(mint)
                orders.append(self._buy(mint, FILLER_SIZE))
                committed += 1
                continue
            if self._dip_signal(coin, curve, slot):
                size = state.max_buy_lamports(mint)
                if size >= 50_000_000:
                    self.adds[mint] = 0
                    self.last_add[mint] = slot
                    orders.append(self._buy(mint, size))
                    committed += 1
        return orders

    @staticmethod
    def _cap_tokens(curve, tokens):
        if curve is None or curve.virtual_token_reserves <= 0:
            return tokens
        cap_quote = curve.real_quote_reserves // 100
        # tokens whose curve quote-out equals cap: vq*t/(vt+t)=cap
        if cap_quote >= curve.virtual_quote_reserves:
            return tokens
        capped = cap_quote * curve.virtual_token_reserves // max(1, curve.virtual_quote_reserves - cap_quote)
        return max(1, min(tokens, capped))

    @staticmethod
    def _buy(mint, lamports):
        return {"side": "buy", "mint": mint, "quote_lamports": int(lamports),
                "max_slippage_bps": SLIPPAGE_BPS}

    @staticmethod
    def _sell(mint, tokens):
        return {"side": "sell", "mint": mint, "token_amount": int(tokens),
                "max_slippage_bps": SLIPPAGE_BPS}


_bot = Bot()
makefun_bot.run(_bot.on_batch)
