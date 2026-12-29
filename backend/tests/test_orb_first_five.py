"""ORB's rule since 2026-12-29 (``ORB_RULE=first5``): the first break of the first five minutes' high, on a day that
opened with volume and rose. The orders, limits, restarts and the close are the old rule's, tested with it.

Behind the made-up day: sessions that close at 100 with a high of 101 and a low of 99 (true range 2, so the stop is
0.20 under the purchase) and 5,000 shares in their first five minutes."""

import asyncio
import os
import subprocess
import sys
from datetime import date, datetime, time, timedelta

import opening_range_breakout_algo as orb
import pytest
from backtest import fetch, runner, scans
from backtest.data import DataStore

from utils import is_trading_day
from utils.market_hours import NY

NOW = datetime(2026, 7, 8, 9, 35, 5, tzinfo=NY)  # a Wednesday
SYM, TODAY = "TSLA", NOW.date()


def row(at, o, h, low, c, v):
    return {"date": str(at), "open": o, "high": h, "low": low, "close": c, "volume": v}


def sessions(n=19, today=TODAY):
    """5-minute bars of the ``n`` sessions before ``today``: the first of each and one at noon."""
    out, day = [], today
    while len(out) < 2 * n:
        day -= timedelta(days=1)
        if is_trading_day(day):
            at = datetime.combine(day, time(9, 30), NY)
            out = [
                row(at, 100, 101, 99, 100, 5000),
                row(at + timedelta(minutes=150), 100, 100, 100, 100, 900),
                *out,
            ]
    return out


def opening(high=100.6, low=100.0, close=100.5, volume=1200):
    """Today's five first minutes: up from 100 to ``close`` within ``low`` .. ``high``."""
    start = NOW.replace(minute=30, second=0)
    return [row(start + timedelta(minutes=i), 100, high, low, close, volume) for i in range(5)]


class Desk:
    """The algo on the mock broker. ``at(h, m, price)`` runs one cycle then; the day's minutes are the opening's and
    one for each ``at``, which trades at that price alone (or up to ``high``)."""

    def __init__(self, broker, monkeypatch):
        self.broker, self.now, self.lines, self.asked = broker, NOW, [], []
        self.before, self.today = sessions(), opening()
        monkeypatch.setattr(orb, "SYMBOLS", [SYM])
        monkeypatch.setattr(orb, "now_ny", lambda: self.now)
        monkeypatch.setattr(orb, "log", self.lines.append)
        self.algo = orb.FirstFiveAlgo()
        self.algo.backend.http = broker.client()

        async def history(symbol, size, duration, use_rth):
            assert symbol == SYM and use_rth
            self.asked.append((size, duration))
            if size == "5 mins":
                return self.before
            return [b for b in self.today if orb._when(b) <= self.now]

        self.algo.backend.history = history

    def at(self, hour, minute, last=None, second=5, high=None):
        self.now = self.now.replace(hour=hour, minute=minute, second=second)
        if last:
            start = self.now.replace(second=0)
            self.today = [b for b in self.today if orb._when(b) != start]
            self.today.append(row(start, last, high or last, last, last, 100))
            self.broker.quotes[SYM] = {"symbol": SYM, "bid": last - 0.01, "ask": last + 0.01, "last": last, "spread_pct": 0.0002}  # fmt: skip
            if SYM in self.broker.positions:
                self.broker.positions[SYM]["marketPrice"] = last
        self.algo.backend._data_checked_at = float("-inf")
        asyncio.run(self.algo._cycle())
        return self.algo.active.get(SYM)

    def said(self, text):
        return any(text in line for line in self.lines)


@pytest.fixture
def desk(broker, monkeypatch):
    return Desk(broker, monkeypatch)


# ---- what is known before the open


def test_the_usual_volume_and_the_true_range():
    rows = sessions()
    rows[-1] |= {"close": 104.0, "high": 104.0}  # yesterday 99 .. 104
    rows[8] |= {"volume": 9e9, "high": 900}  # the 15th session back: too old
    rows += [row(NOW.replace(minute=30, second=0), 1, 900, 1, 1, 9e9)]  # today's doesn't count
    got = orb.sessions_before(rows, TODAY)
    assert got.volume == 5000 and got.atr == pytest.approx((13 * 2 + 5) / 14)


def test_a_gap_belongs_to_the_true_range():
    rows = sessions()
    for bar in rows[-2:]:  # yesterday 105 .. 107, after a close at 100
        bar |= {"open": 106, "high": 107, "low": 105, "close": 106}
    assert orb.sessions_before(rows, TODAY).atr == pytest.approx((13 * 2 + 7) / 14)


def test_a_history_with_a_hole_is_unknown():
    assert orb.sessions_before(sessions(14), TODAY) is not None
    assert orb.sessions_before(sessions(13), TODAY) is None
    assert orb.sessions_before(sessions()[:-2], TODAY) is None, "yesterday isn't there"
    assert orb.sessions_before(sessions()[:-2] + sessions()[-1:], TODAY) is None, "nor its open"
    assert orb.sessions_before([], TODAY) is None


# ---- the purchase


def test_the_first_break_is_bought_and_nothing_moves_its_stop(desk):
    assert desk.at(9, 35, 100.55) is None and not desk.algo.traded_today, "still in the range"
    pos = desk.at(9, 36, 100.70)
    limit = round(100.71 * (1 + orb.QUOTE_BUFFER_PCT), 2)
    assert (
        pos.shares == min(int(15 / (limit - 100.51)), int(1500 / limit)) == 14
    )  # sized off the ask's stop
    bracket, stop = desk.broker.orders_of(
        "stop"
    )  # filled at the limit, above the ask: the stop follows
    assert bracket["stop_price"] == 100.51 and len(desk.broker.cancelled) == 1
    assert pos.entry_price == limit and stop["stop_price"] == pos.stop_price == round(
        limit - 0.20, 2
    )
    assert SYM in desk.algo.traded_today
    for minute, price in ((40, 101.5), (50, 104.0), (55, 101.0)):  # far past +1R and +2R, and back
        assert desk.at(9, minute, price) is pos
    assert desk.broker.orders_of("stop") == [bracket, stop] and not desk.broker.orders_of(
        "trailing-stop"
    )
    assert len(desk.broker.cancelled) == 1
    desk.at(15, 55, 103.0)
    assert not desk.algo.active and not desk.broker.positions, "out before the close"


def test_a_fill_at_the_ask_keeps_the_brackets_stop(desk, monkeypatch):
    monkeypatch.setattr(orb, "QUOTE_BUFFER_PCT", 0.0)
    pos = desk.at(9, 36, 100.70)
    assert pos.entry_price == 100.71 and pos.stop_price == 100.51
    assert len(desk.broker.orders_of("stop")) == 1 and not desk.broker.cancelled


def test_a_refused_new_stop_puts_the_old_one_back(desk, monkeypatch):
    real, asked = desk.algo.backend.place_stop, []

    async def place_stop(symbol, shares, price, *args, **kwargs):
        asked.append(price)
        return None if len(asked) == 1 else await real(symbol, shares, price, *args, **kwargs)

    monkeypatch.setattr(desk.algo.backend, "place_stop", place_stop)
    pos = desk.at(9, 36, 100.70)
    assert asked == [100.61, 100.51] and pos.stop_price == 100.51 and pos.hard_stop_id is not None
    assert any("re-armed @ 100.51" in line for line in desk.lines)


@pytest.mark.parametrize(
    ("first", "why"),
    [
        (opening(volume=990), "less volume than usual"),
        (opening(close=99.9, low=99.8), "it didn't rise"),
        (opening(close=100.0), "it didn't rise"),
        (opening(high=100.1, close=100.05), "range outside tradable band"),
        (opening(low=97.0), "range outside tradable band"),
    ],
)
def test_a_day_the_first_minutes_rule_out(desk, first, why):
    desk.today = first
    desk.at(9, 35, 100.0)
    assert desk.said(f"{why}; no trade today") and SYM in desk.algo.traded_today
    desk.at(9, 36, 101.0)
    assert not desk.broker.orders


def test_volume_exactly_as_usual_is_enough(desk):
    desk.today = opening(volume=1000)
    assert desk.at(9, 35, 100.70)


def test_an_unfinished_range_is_waited_for(desk):
    desk.at(9, 35, second=2)  # the minute after it hasn't traded yet: its last bar may still change
    assert not desk.algo.ranges and not desk.algo.traded_today
    desk.today.pop()  # a minute is missing
    desk.at(9, 35, 100.70, second=12)
    assert not desk.algo.ranges and not desk.algo.traded_today
    desk.today = opening()
    assert desk.at(9, 35, 100.70, second=22)


def test_a_break_seen_too_late_is_left_alone(desk):
    """Started at 10:30, the break was at 9:41: what is above the high now isn't the first break."""
    desk.today.append(row(NOW.replace(minute=41, second=0), 100.7, 100.8, 100.2, 100.3, 100))
    desk.at(10, 30, 100.9)
    assert desk.said("broke 100.60 at 09:41, too long ago") and SYM in desk.algo.traded_today
    assert not desk.broker.orders


def test_back_under_the_high_waits_for_a_minute_and_no_longer(desk):
    desk.at(9, 40, 100.5, high=100.7)  # traded above it, now under it
    assert not desk.broker.orders and SYM not in desk.algo.traded_today
    assert desk.at(9, 41, 100.65)
    assert (
        len(desk.broker.orders_of("stop")) == 2
    )  # one purchase: the bracket's stop and the moved one


def test_between_two_reads_of_the_bars_the_last_price_tells(desk):
    desk.at(9, 40, 100.5)
    asked = len(desk.asked)
    assert desk.algo._pause() == orb.FIRST_POLL_SECONDS
    assert desk.at(9, 40, 100.5, second=7) is None
    assert desk.at(9, 40, 100.7, second=9) and len(desk.asked) == asked
    desk.at(12, 0, 100.7)
    assert desk.algo._pause() == orb.CYCLE_SECONDS


def test_without_a_look_for_a_while_the_whole_morning_is_read(desk):
    desk.at(9, 35, 100.5)
    desk.at(9, 36, 100.5)
    assert desk.asked[-2:] == [("1 min", "1 D"), ("1 min", orb.BREAKOUT_CHECK_DURATION)]
    desk.at(9, 50, 100.5)  # as when three positions were open until now
    assert desk.asked[-1] == ("1 min", "1 D")


@pytest.mark.parametrize(("hour", "minute", "buys"), [(11, 29, True), (11, 30, False)])
def test_no_purchase_from_half_past_eleven(desk, hour, minute, buys):
    assert bool(desk.at(hour, minute, 100.7)) is buys


# ---- the history


def test_the_history_is_read_while_the_range_forms(desk):
    desk.at(9, 31)
    assert desk.asked == [("5 mins", orb.FIRST_HISTORY)] and SYM in desk.algo.before
    desk.at(9, 33)
    assert desk.at(9, 35, 100.7) and len([a for a in desk.asked if a[0] == "5 mins"]) == 1
    desk.at(12, 0)
    desk.now += timedelta(days=1)  # Thursday: Wednesday's numbers are old
    desk.at(9, 31)
    assert SYM not in desk.algo.before and len([a for a in desk.asked if a[0] == "5 mins"]) == 2


def test_a_missing_history_is_asked_for_once_a_minute(desk):
    late, desk.before = desk.before, []
    for second in (5, 15, 25):
        desk.at(9, 32, second=second)
    assert len(desk.asked) == 1
    desk.at(9, 35, 100.7)
    assert not desk.broker.orders and SYM not in desk.algo.traded_today, "unknown isn't a no"
    desk.before = late
    assert desk.at(9, 36, 100.7)


# ---- which rule runs


@pytest.mark.parametrize(
    ("rule", "out"),
    [(None, "FirstFiveAlgo"), ("range15", "OpeningRangeBreakoutAlgo"), ("x", None)],
)
def test_the_switch(rule, out):
    env = {k: v for k, v in os.environ.items() if not k.startswith("ORB_")}
    env |= {"ORB_RULE": rule} if rule else {}
    code = "import opening_range_breakout_algo as m; print(type(m.make_algo()).__name__)"
    folder = os.path.dirname(orb.__file__)
    r = subprocess.run([sys.executable, "-c", code], cwd=folder, env=env, capture_output=True, text=True, check=False)  # fmt: skip
    assert r.stdout.strip() == out if out else "first5 or range15" in r.stderr


# ---- whole simulated days (made-up prices)

NAMES = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH"]
LAST = date(2026, 11, 27)  # a half day
SMALL = {"FIRST_DAYS": 3, "SYMBOLS": NAMES, "MAX_CONCURRENT": 8, "DAILY_LOSS_LIMIT": -999.0}


@pytest.fixture(scope="module", params=[3, 8])
def market(request, tmp_path_factory):
    store = DataStore(str(tmp_path_factory.mktemp("first") / "gen"))
    fetch.generate(store, NAMES, 9, LAST, seed=request.param, say=lambda _: None)
    return store


def replay(store, day, **more):
    (label, start, end) = runner.windows(store, day, day, (time(9, 25), time(16, 5)), False)[0]
    task = {"algo": "orb", "data_dir": store.root, "label": label, "start": start, "end": end}
    r = runner.run_window(task | more | {"overrides": SMALL | more.get("overrides", {})})
    assert r["error"] is None, r["error"]
    assert r["open"] == [] and r["working"] == [], "flat, and no order left"
    return r


def by_the_rule(store, symbol, day):
    """The minute of the first break on a day that qualifies, straight from the bars; None on others."""
    days: dict[date, list] = {}
    for b in store.bars(symbol):
        days.setdefault(datetime.fromtimestamp(b.ts, NY).date(), []).append(b)
    past = [days[d] for d in sorted(days) if d < day][-3:]
    first, later = days[day][:5], days[day][5:120]
    high, low = max(b.high for b in first), min(b.low for b in first)
    usual = sum(b.volume for bars in past for b in bars[:5]) / 3
    if (
        not orb.MIN_OR_RANGE_PCT <= (high - low) / low <= orb.MAX_OR_RANGE_PCT
        or sum(b.volume for b in first) < usual
        or first[-1].close <= first[0].open
    ):
        return None
    broke = next((b.ts for b in later if b.high > high), None)
    return broke and datetime.fromtimestamp(broke, NY)


def test_the_algo_trades_what_the_rule_says(market):
    days = [d for d in market.days(NAMES) if d > date(2026, 11, 18)]
    traded = missed = 0
    for day in days:
        entries = {t["symbol"]: datetime.fromisoformat(t["entry_time"]) for t in replay(market, day)["trades"]}  # fmt: skip
        for symbol in NAMES:
            want = by_the_rule(market, symbol, day)
            if want is None:
                assert symbol not in entries, (symbol, day)
            elif symbol in entries:  # a break that fell back at once may be missed
                late = entries[symbol] - want
                assert timedelta(0) <= late < timedelta(minutes=2.5), (symbol, day)
                traded += 1
            else:
                missed += 1
    assert traded >= 5 and missed <= traded, (traded, missed)


def test_a_scan_is_read_at_0936(market, tmp_path):
    code = "SCAN_stVolumeVsAvg5min_DESC"
    at = datetime.combine(LAST, time(9, 35, 16), NY).timestamp()
    names = [{"ts": at, "ny": "", "slot": "09:35", "rank": i, "symbol": s} for i, s in enumerate(["CCC", "AAA"])]  # fmt: skip
    scans.append(str(tmp_path / "scans"), LAST, code, names)
    out = tmp_path / "out"
    replay(market, LAST, scans_dir=str(tmp_path / "scans"), out_dir=str(out), overrides={"UNIVERSE_SCAN": code})  # fmt: skip
    log = (out / "algo.log").read_text()
    assert "09:36" in log.split("universe from")[0].splitlines()[-1]
    assert "[AAA] first 5 min" in log and "[CCC] first 5 min" in log and "[BBB]" not in log
