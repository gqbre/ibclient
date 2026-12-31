"""Top trade rate's pullback rule (``TTR_RULE=pullback``): company figures say which stocks may trade,
the chart says when, a stop and a trailing stop say when to leave.

From the scanner's names: common shares and ADRs, $5 or more, $20M traded a day, spread 0.20% or
less, company score in the better half (``company_score``). Buy when the price is above today's open
and VWAP, volume is twice normal for the time of day, the price came within a quarter of a daily
range of VWAP in the last 30 minutes, the last finished 5-minute bar closed above the highs of the
three before it, and the entry is within half a range of VWAP. The stop is one daily range under the
entry; from one range up, IB turns it into a trail one range behind. Out at 15:55. $1,500 a trade,
one a stock a day, four a day, three at once, no more buying after $300 lost in the day.

It was not backtested before it went on paper.

The scanner ranking keeps running and logging as before (``ranker``, the book rule's object, which
places no order here): the shadow ranking's forward test reads those logs.
"""

import asyncio
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Any

from . import company_score
from .client import BackendClient, algo_ref, is_trail, order_work
from .fills import read_exit_fill, realized_today
from .market_hours import clock, close_shifted, is_rth, now_ny
from .market_hours import session as market_session

NOTIONAL = 1500.0
MAX_TRADES_A_DAY = 4
MAX_POSITIONS = 3
DAILY_LOSS_LIMIT = -300.0
MIN_PRICE = 5.0
MIN_DOLLAR_VOLUME = 20_000_000
MAX_SPREAD_PCT = 0.002
MIN_RVOL = 2.0
RANGE_DAYS = 14
PULLBACK_MINUTES = 30
NEAR_VWAP = 0.25  # of a daily range: how close the pullback came
STRETCHED = 0.5  # of a daily range: how far above VWAP an entry may be
TRIGGER_BARS = 3
BUY_THROUGH = 0.001  # the limit: this far through the ask
FIRST_ENTRY = time(9, 50)
LAST_ENTRY = time(15, 50)
FLATTEN_AT = time(15, 55)
CYCLE_SECONDS = 10
ORDER_REF = algo_ref("top_trade_rate")


@dataclass(frozen=True)
class Signal:
    vwap: float
    price: float


def daily_range(days: list[dict], today: str) -> tuple[float, float] | None:
    """(mean high - low, mean dollar volume) of the last ``RANGE_DAYS`` finished days."""
    done = [b for b in days if str(b.get("date", "")).replace("-", "")[:8] < today]
    done = [b for b in done[-RANGE_DAYS:] if b.get("high") and b.get("low") and b.get("close")]
    if len(done) < RANGE_DAYS:
        return None
    return (
        sum(b["high"] - b["low"] for b in done) / len(done),
        sum(b["close"] * (b.get("volume") or 0) for b in done) / len(done),
    )


def signal(bars: list[dict], adr: float, now: datetime) -> Signal | None:
    """The chart's conditions on today's 1-minute bars (New York times). Only finished 5-minute bars
    and the minutes in them are read."""
    finished = now - timedelta(
        minutes=now.minute % 5, seconds=now.second, microseconds=now.microsecond
    )
    minutes, value, volume = [], 0.0, 0.0
    for bar in bars:
        at = datetime.fromisoformat(str(bar["date"]))
        if (
            at.date() != now.date()
            or at.time() < time(9, 30)
            or at.replace(tzinfo=None) >= finished.replace(tzinfo=None)
        ):
            continue
        shares = bar.get("volume") or 0.0
        value += (bar["high"] + bar["low"] + bar["close"]) / 3 * shares
        volume += shares
        if volume > 0:
            minutes.append((at, bar, value / volume))
    groups: dict[tuple[int, int], list[dict]] = {}
    for at, bar, _ in minutes:
        groups.setdefault((at.hour, at.minute // 5), []).append(bar)
    five = [(max(b["high"] for b in g), g[-1]["close"]) for g in groups.values()]
    if len(five) <= TRIGGER_BARS:
        return None
    price, vwap = five[-1][1], minutes[-1][2]
    if price <= max(high for high, _ in five[-1 - TRIGGER_BARS : -1]):
        return None
    if price <= minutes[0][1]["open"] or price <= vwap:
        return None
    since = finished.replace(tzinfo=None) - timedelta(minutes=PULLBACK_MINUTES)
    if not any(
        bar["low"] - line <= NEAR_VWAP * adr
        for at, bar, line in minutes
        if at.replace(tzinfo=None) >= since
    ):
        return None
    return Signal(vwap=vwap, price=price)


@dataclass
class Position:
    symbol: str
    shares: int
    entry_price: float
    adr: float
    stop_price: float  # the stop working now, as this algo placed it
    entry_time: datetime
    stop_id: int | None = None
    native: bool = True  # IB converts the stop to the trail itself
    best: float = 0.0
    last_price: float = 0.0
    # where the trail starts and what it never goes below: IB's are priced off the entry's limit
    trigger: float = 0.0
    floor: float = 0.0

    def __post_init__(self) -> None:
        self.trigger = self.trigger or self.entry_price + self.adr
        self.floor = self.floor or self.entry_price

    def level(self) -> float:
        """Where the exit order should be, from the best price seen."""
        if self.best < self.trigger:
            return self.stop_price
        return max(self.stop_price, self.floor, self.best - self.adr)


class PullbackAlgo:
    def __init__(self, ranker: Any, log: Any) -> None:
        self.ranker = ranker
        self.backend: BackendClient = ranker.backend
        self.log = log
        self.active: dict[str, Position] = {}
        self.day_state = ranker.pullback_state
        self.traded_today: set[str] = set()
        self._day: date | None = None
        self._scores: company_score.Scores | None = None
        self._looked: datetime | None = None  # the 5-minute bar last looked at
        self._ranges: dict[str, tuple[float, float]] = {}
        self._running = False

    async def close(self) -> None:
        await self.backend.aclose()

    # --- the day ---

    def _new_day(self) -> None:
        today = now_ny().date()
        if self._day == today:
            return
        self._day, self._scores, self._looked = today, None, None
        self._ranges = {}
        saved = self.day_state.load(today).get("traded")
        self.traded_today = {str(s) for s in saved} if isinstance(saved, list) else set()

    def _burn(self, symbol: str) -> None:
        self.traded_today.add(symbol)
        if self._day and not self.day_state.save(self._day, traded=sorted(self.traded_today)):
            self.log(f"[{symbol}] could not save today's entries to {self.day_state.path}")

    async def _load_scores(self) -> company_score.Scores | None:
        if self._scores is None:
            day = now_ny().date().isoformat()
            try:
                if clock.simulated():  # nothing may await real work there
                    self._scores = company_score.for_day(day)
                else:
                    self._scores = await asyncio.to_thread(company_score.for_day, day)
                self.log(
                    f"company scores for {day}: the better half starts at {self._scores.middle:.2f}"
                )
            except Exception as e:
                self.log(f"company scores unreadable, no buying: {type(e).__name__}: {e}")
        return self._scores

    # --- entries ---

    async def _room(self) -> bool:
        if len(self.active) >= MAX_POSITIONS or len(self.traded_today) >= MAX_TRADES_A_DAY:
            return False
        execs = await self.backend.executions()
        if execs is None:
            return False
        return realized_today(execs, ORDER_REF, now_ny()) > DAILY_LOSS_LIMIT

    async def _scan(self) -> list[str]:
        """The scanner's eligible names, ranked and logged as the book rule did."""
        ranker = self.ranker
        ranker.scan_symbols = await ranker.fetch_top_trade_rate()
        positions = await self.backend.positions_or_none()
        if positions is None:
            return []
        held = {s for s, p in positions.items() if (p.get("position") or 0) != 0}
        eligible = []
        for symbol in ranker.scan_symbols:
            if symbol not in held and await ranker._allowed_contract(symbol):
                eligible.append(symbol)
        await ranker._ranked_order(eligible, ranker.scan_symbols)
        if ranker._rank_time is not None:
            ranker._log_rank(ranker._rank_time)
            ranker._log_shadow(ranker._rank_time)
            ranker._rank_time = None
        ranker._bars.clear()
        return eligible

    async def _look(self, eligible: list[str]) -> None:
        """Once per finished 5-minute bar: buy what meets every condition, best score first."""
        now = now_ny()
        bar = now.replace(minute=now.minute - now.minute % 5, second=0, microsecond=0)
        if bar == self._looked or not FIRST_ENTRY <= now.time() < close_shifted(LAST_ENTRY, now):
            return
        scores = await self._load_scores()
        if scores is None:
            return
        self._looked = bar
        ranked = sorted(
            (
                (score, s)
                for s in eligible
                if s not in self.traded_today
                and (score := scores.of(s)) is not None
                and score >= scores.middle
            ),
            reverse=True,
        )
        for _, symbol in ranked:
            if not await self._room():
                return
            try:
                await self._check(symbol)
            except Exception as e:
                self.log(f"[{symbol}] entry check error: {type(e).__name__}: {e}")
        self.log(
            f"pullback look {bar:%H:%M}: {len(eligible)} eligible, {len(ranked)} in the better half"
        )

    async def _check(self, symbol: str) -> None:
        contract = await self.ranker._contract(symbol)
        if not contract or contract.get("stockType") not in ("COMMON", "ADR"):
            return
        daily = await self._daily(symbol)
        if daily is None or daily[1] < MIN_DOLLAR_VOLUME:
            return
        adr = daily[0]
        found = signal(
            await self.backend.history(symbol, "1 min", "1 D", use_rth=True), adr, now_ny()
        )
        if found is None or found.price < MIN_PRICE:
            return
        rvol = await self.backend.rvol(symbol)
        if rvol is None or rvol < MIN_RVOL:
            return
        await self._buy(symbol, adr, found.vwap)

    async def _daily(self, symbol: str) -> tuple[float, float] | None:
        if symbol not in self._ranges:
            days = await self.backend.history(symbol, "1 day", "2 M", use_rth=True)
            found = daily_range(days, now_ny().strftime("%Y%m%d"))
            if found is None:
                return None
            self._ranges[symbol] = found
        return self._ranges[symbol]

    @order_work
    async def _buy(self, symbol: str, adr: float, vwap: float) -> None:
        if not await self.backend.market_data_live():
            return
        quote = await self.backend.quote(symbol)
        ask, spread = (quote or {}).get("ask"), (quote or {}).get("spread_pct")
        if not ask or spread is None or spread > MAX_SPREAD_PCT:
            return
        limit = round(ask * (1 + BUY_THROUGH), 2)
        if limit - vwap > STRETCHED * adr:
            return
        size = await self.backend.size_today()
        shares = int(NOTIONAL * min(size, 1) / limit)  # a cap: a larger size doesn't raise it
        stop = round(limit - adr, 2)
        if shares < 1 or stop <= 0:
            return
        self._burn(symbol)  # one try a stock a day, filled or not
        self.log(
            f"[{symbol}] PULLBACK BUY {shares} @ {limit:.2f} (stop {stop:.2f}, range {adr:.2f}, VWAP {vwap:.2f})"
        )
        result = await self.backend.enter_with_stop(
            symbol,
            "BUY",
            shares,
            limit,
            stop,
            exits={
                "stop_adjust_trigger_price": round(limit + adr, 2),
                "stop_adjust_stop_price": limit,
                "stop_adjust_trailing_amount": round(adr, 2),
            },
        )
        if not result or result["filled"] <= 0:
            self.log(f"[{symbol}] entry did not fill")
            return
        price = result["avgFillPrice"] or limit
        self.active[symbol] = Position(
            symbol, result["filled"], price, adr, stop, now_ny(),
            stop_id=result["stopOrderId"], native=result["native"], best=price, last_price=price,
            trigger=round(limit + adr, 2), floor=limit,
        )  # fmt: skip
        self.log(f"[{symbol}] filled {result['filled']} @ {price:.2f} | stop @ {stop:.2f}")

    # --- held positions ---

    async def _monitor(self) -> None:
        if not self.active:
            return
        positions = await self.backend.positions_or_none()
        if positions is None:
            return
        for symbol, pos in list(self.active.items()):
            held = positions.get(symbol)
            if held is None or (held.get("position") or 0) == 0:
                if (now_ny() - pos.entry_time).total_seconds() >= 15:
                    await self._exited(pos)
                continue
            price = float(held.get("marketPrice") or 0.0)
            if price <= 0:
                continue
            pos.last_price, pos.best = price, max(pos.best, price)
            if await self.backend.stop_failed(symbol, 1, pos.level(), price):
                await self._close(pos, "stop didn't fire")
            elif not pos.native and pos.level() >= pos.stop_price + 0.1 * pos.adr:
                await self._raise_stop(pos, round(pos.level(), 2))

    @order_work
    async def _raise_stop(self, pos: Position, level: float) -> None:
        """The trail by hand, for a position without IB's (a partial fill, a restart)."""
        if await self.backend.cancel_confirmed(pos.stop_id, pos.symbol, pos.shares) != "done":
            return
        new = await self.backend.place_stop(pos.symbol, pos.shares, level)
        if new is None:
            pos.stop_id = await self.backend.place_stop(pos.symbol, pos.shares, pos.stop_price)
            return
        pos.stop_id, pos.stop_price = new, level
        self.log(f"[{pos.symbol}] stop raised to {level:.2f}")

    async def _exited(self, pos: Position) -> None:
        filled = await read_exit_fill(
            self.backend.executions, pos.symbol, ORDER_REF, "SLD", pos.shares, pos.entry_time
        )
        price = filled or pos.last_price or pos.entry_price
        how = f"@ {price:.2f} (fills)" if filled else f"~@ {price:.2f} est."
        realized = (price - pos.entry_price) * pos.shares
        self.log(f"[{pos.symbol}] exited {how} realized={realized:+.2f} before fees")
        await self.backend.cancel(pos.stop_id)
        self.active.pop(pos.symbol, None)

    @order_work
    async def _close(self, pos: Position, why: str) -> None:
        if await self.backend.exited(pos.symbol, pos.shares, pos.stop_id):
            await self._exited(pos)
            return
        self.log(f"[{pos.symbol}] closing: {why}")
        await self.backend.cancel(pos.stop_id)
        pos.stop_id = None
        await self.backend.quote(pos.symbol)  # so the close has an arrival quote (execq)
        if await self.backend.close_symbol(pos.symbol, pos.shares):
            await self._exited(pos)
            return
        if self.backend.close_found_flat(pos.symbol):
            return
        # Never a second stop beside one that may still be working: the next cycle tries again
        orders = await self.backend.open_orders()
        if orders is None:
            return
        gone = ("PendingCancel", "Cancelled", "ApiCancelled")
        keep = await self.backend.adopt_exit_order(
            pos.symbol, [o for o in orders if o.get("status") not in gone]
        )
        if keep:
            pos.stop_id = keep.get("orderId")
        else:
            pos.stop_id = await self.backend.place_stop(
                pos.symbol, pos.shares, round(pos.level(), 2)
            )
        self.log(f"[{pos.symbol}] close failed; stop {pos.stop_id} working; will retry")

    def _due(self, pos: Position) -> bool:
        now = now_ny()
        return now.time() >= close_shifted(FLATTEN_AT, now) or pos.entry_time.date() < now.date()

    async def flatten_owned(self) -> None:
        for pos in list(self.active.values()):
            await self._close(pos, "flatten")

    async def restore_stops(self, held: dict[str, float]) -> dict[str, str | None]:
        out: dict[str, str | None] = {}
        for symbol, shares in held.items():
            pos = self.active.get(symbol)
            out[symbol] = (
                await self.backend.protect(symbol, int(shares), round(pos.level(), 2), "SELL")
                if pos and shares > 0
                else None
            )
        return out

    async def _reconcile(self) -> None:
        """Take over what this algo holds after a restart, keeping the stop or trail already working."""
        self._new_day()
        positions = await self.backend.owned_positions_answered()
        orders = (await self.backend.open_orders_answered()) if positions else []
        for symbol, item in positions.items():
            shares = int(item.get("position") or 0)
            entry = float(item.get("avgCost") or item.get("marketPrice") or 0.0)
            if shares <= 0 or entry <= 0:
                continue
            daily = await self._daily(symbol)
            adr = daily[0] if daily else entry * 0.03
            price = float(item.get("marketPrice") or entry)
            pos = Position(symbol, shares, entry, adr, round(entry - adr, 2), now_ny(),
                           best=max(entry, price), last_price=price)  # fmt: skip
            keep = await self.backend.adopt_exit_order(symbol, orders)
            if keep is None:
                pos.native = False
                pos.stop_id = await self.backend.place_stop(symbol, shares, pos.stop_price)
            else:
                pos.stop_id = keep.get("orderId")
                pos.native = is_trail(keep) or bool(keep.get("adjustedStopPrice"))
                # IB's trigger was priced off the entry's limit, at most this far over the fill
                pos.floor = float(keep.get("adjustedStopPrice") or entry)
                pos.trigger = float(keep.get("triggerPrice") or entry * (1 + BUY_THROUGH) + adr)
                if not is_trail(keep):
                    pos.stop_price = float(keep.get("auxPrice") or pos.stop_price)
            self.active[symbol] = pos
            self._burn(symbol)
            self.log(f"[{symbol}] adopted {shares} @ {entry:.2f}; stop {pos.stop_id}")

    # --- the loop ---

    async def cycle(self) -> None:
        self._new_day()
        now = now_ny()
        if market_session(now) == "CLOSED":
            return
        for pos in [p for p in self.active.values() if self._due(p)]:
            await self._close(pos, "end of the day")
        if not is_rth(now):
            return
        await self._monitor()
        if now.time() >= close_shifted(LAST_ENTRY, now):
            return
        eligible = await self._scan()
        await self._look(eligible)

    async def run(self) -> None:
        await self._reconcile()
        self._running = self.ranker._running = True
        self.log(
            f"algo running: rule=pullback sessions=RTH ${NOTIONAL:.0f} a trade, {MAX_TRADES_A_DAY} a day, "
            f"{MAX_POSITIONS} at once, day loss limit {DAILY_LOSS_LIMIT:+.0f}"
        )

        async def cycles() -> None:
            while self._running:
                try:
                    await self.cycle()
                except Exception as e:
                    self.log(f"cycle error: {type(e).__name__}: {e}")
                await asyncio.sleep(CYCLE_SECONDS)

        await asyncio.gather(cycles(), self.ranker._quote_loop(), self.ranker._shadow_loop())
