"""Top trade rate's shadow ranking: scored and logged beside the live one, decides nothing."""

import asyncio
import math

import pytest
import top_trade_rate_algo as ttr
from backtest.sim import runner

from tests.strategies.test_ttr_ranking import ranked_algo  # noqa: F401 - a fixture

TODAY = "2026-12-28"


def _days(step=0.0, today_open=None, n=30, spread=1.0):
    """n daily bars up to yesterday, each `step` higher, and today's when it has opened."""
    out = []
    for i in range(n):
        close = 100 * (1 + step) ** (i - n + 1)
        out.append({"date": f"2020-01-{i + 1:02d}", "open": close, "close": close,
                    "high": close + spread / 2, "low": close - spread / 2})  # fmt: skip
    if today_open:
        out.append({"date": TODAY, "open": today_open, "high": 200, "low": 1, "close": 150})
    return out


def _ranked(**parts):
    c = ttr.RankCandidate(symbol="A", scan_rank=0, scan_size=5)
    c.parts = dict.fromkeys(ttr.RANK_WEIGHTS, 0.5) | parts
    return c


def test_facts_come_from_the_days_before_today():
    f = ttr.shadow_facts(_days(0.01, 101.0), {"growth": {"revenue": -0.2}}, TODAY)
    assert f.trend == pytest.approx(1.01**20 - 1)  # today's own bar isn't in it
    assert 0.0095 < f.day_range < 0.0115
    assert (f.open, f.sales_growth) == (101.0, -0.2)


@pytest.mark.parametrize("figures", [None, {}, {"growth": None}, {"growth": {"revenue": None}}])
def test_what_is_missing_stays_unknown(figures):
    f = ttr.shadow_facts(_days(0.01, None, n=20), figures, TODAY)
    assert (f.trend, f.day_range, f.open, f.sales_growth) == (None, None, None, None)
    assert (f.days_read, f.figures_read) == (True, figures is not None)
    assert ttr.shadow_uptrend(f, 100.0) == (0.5, None)


def test_a_rise_over_weeks_lifts_and_todays_run_up_takes_off():
    facts = ttr.ShadowFacts(trend=0.02 * math.sqrt(20), day_range=0.02, open=100.0)
    calm, run = ttr.shadow_uptrend(facts, 100.0)
    assert calm == pytest.approx(0.5 + 0.5 * math.tanh(1)) and run == 0
    half, run = ttr.shadow_uptrend(facts, 101.0)
    assert half == pytest.approx(calm - 0.25) and run == pytest.approx(0.5)
    assert ttr.shadow_uptrend(facts, 110.0)[0] == pytest.approx(calm - 0.5)  # at most 0.5 off
    assert ttr.shadow_uptrend(facts, 95.0)[0] == pytest.approx(calm)  # a fall today adds nothing
    facts.trend = -facts.trend
    assert ttr.shadow_uptrend(facts, 100.0)[0] == pytest.approx(1 - calm)


def test_the_weights_add_up_and_the_minute_trend_is_out():
    assert sum(ttr.SHADOW_WEIGHTS.values()) == pytest.approx(1)
    still, fast = (ttr.shadow_rank([_ranked(trend=t)], {}, {})[0][1] for t in (0.0, 1.0))
    assert still == fast == pytest.approx(0.5)


def test_only_shrinking_sales_cost_points():
    score = lambda g: ttr.shadow_rank([_ranked()], {"A": ttr.ShadowFacts(sales_growth=g)}, {})[0][1]  # noqa: E731
    assert score(None) == score(0.0) == score(0.5) == pytest.approx(0.5)
    assert score(-0.01) == pytest.approx(0.4)


def _run(algo, names, rounds=1, read=True):
    async def go():
        for _ in range(rounds):
            await algo.refresh_watch(names)
            while read and await algo._shadow_read():
                pass
        await algo.backend.aclose()

    asyncio.run(go())


@pytest.fixture
def logged(ranked_algo, monkeypatch):  # noqa: F811
    tt, algo, names = ranked_algo
    rows = {"top_trade_rate_rank": [], "top_trade_rate_shadow": []}
    monkeypatch.setattr(tt.run_logger, "append_csv", lambda n, r: rows.setdefault(n, []).append(r))
    monkeypatch.setattr(tt, "SHADOW_RANK", True)
    return algo, names, rows


def _daily(monkeypatch, algo, days, figures=None):
    """Daily bars and figures by symbol, or an exception to raise; the rest stays the broker's.
    ``figures``: a dict (a name not in it has none) or a function; None = not answered."""
    history, get, asked = algo.backend.history, algo.backend.get, []

    async def daily(symbol, bar_size, duration, use_rth, **kw):
        if bar_size != "1 day":
            return await history(symbol, bar_size, duration, use_rth, **kw)
        asked.append(symbol)
        if isinstance(days, Exception):
            raise days
        return days(symbol)

    async def answer(path, **kw):
        if not path.startswith("/fundamentals/"):
            return await get(path, **kw)
        symbol = path.rsplit("/", 1)[1]
        got = figures(symbol) if callable(figures) else (figures or {}).get(symbol, {})
        return {"success": True, "data": got} if got else got

    monkeypatch.setattr(algo.backend, "history", daily)
    monkeypatch.setattr(algo.backend, "get", answer)
    return asked


@pytest.fixture
def clock(monkeypatch):
    """The time by hand: seconds, and the hour in New York (10 = after the open)."""
    t = {"s": 1000.0, "hour": 10}
    day = ttr.now_ny()
    monkeypatch.setattr(ttr.clock, "monotonic", lambda: t["s"])
    monkeypatch.setattr(ttr, "now_ny", lambda: day.replace(hour=t["hour"]))
    return t


def _read_all(algo):
    async def go():
        while await algo._shadow_read():
            pass

    asyncio.run(go())


def _with_open(step=0.0):
    today = ttr.now_ny().date().isoformat()
    return [*_days(step), {"date": today, "open": 100.0, "high": 101, "low": 99, "close": 100}]


def test_every_ranked_name_is_logged_beside_its_live_place(logged, monkeypatch):
    algo, names, rows = logged
    today = ttr.now_ny().date().isoformat()

    def days(symbol):  # S0, the live ranking's last, has risen for weeks; the others fell
        bars = _days(0.03 if symbol == "S0" else -0.03)
        return [*bars, {"date": today, "open": 1e6, "high": 1e6, "low": 1e6, "close": 1e6}]

    asked = _daily(monkeypatch, algo, days, {"S5": {"growth": {"revenue": -0.3}}})
    _run(algo, names, rounds=2)
    shadow, live = rows["top_trade_rate_shadow"], rows["top_trade_rate_rank"]
    assert len(shadow) == len(live) == 2 * len(names)
    assert {(r["time"], r["symbol"], r["live_position"], r["live_score"], r["depth"]) for r in shadow} == {
        (r["time"], r["symbol"], r["position"], r["score"], r["depth"]) for r in live
    }  # fmt: skip
    first, second = shadow[: len(names)], shadow[len(names) :]
    assert all(r["trend"] == "" and r["p_uptrend"] == 0.5 for r in first)  # not read yet: neutral
    assert [r["position"] for r in second] == list(range(len(names)))
    by = {r["symbol"]: r for r in second}
    assert by["S0"]["p_uptrend"] > 0.9 > 0.1 > by["S5"]["p_uptrend"]
    assert by["S5"]["sales_growth"] == -0.3 and by["S0"]["sales_growth"] == ""
    assert sorted(asked) == sorted(names)  # each once: complete names aren't read again


def test_the_watched_names_are_the_live_rankings(logged, monkeypatch):
    """The shadow puts S0 first; the depth lines still go to the live ranking's best."""
    algo, names, rows = logged
    monkeypatch.setattr(ttr, "SHADOW_WEIGHTS", {"uptrend": 1.0})
    _daily(monkeypatch, algo, lambda s: _days(0.03 if s == "S0" else -0.03))
    _run(algo, names, rounds=2)
    assert (
        next(r for r in reversed(rows["top_trade_rate_shadow"]) if r["position"] == 0)["symbol"]
        == "S0"
    )
    assert set(algo.watching) == {"S5", "S4"}


def test_a_scan_asks_for_nothing_itself(logged, monkeypatch):
    algo, names, _ = logged
    asked = _daily(monkeypatch, algo, lambda s: _days())
    _run(algo, names, rounds=2, read=False)
    assert asked == []


def test_a_complete_name_is_read_once_and_a_missing_one_after_a_pause(logged, monkeypatch, clock):
    algo, names, _ = logged
    down = {"on": True}
    asked = _daily(monkeypatch, algo, lambda s: [] if down["on"] and s == "S1" else _with_open())
    _run(algo, names)
    assert sorted(asked) == sorted(names)  # S1 too: not again at once
    clock["s"] += ttr.SHADOW_RETRY_SECONDS - 1
    _read_all(algo)
    assert len(asked) == len(names)
    clock["s"] += 1
    down["on"] = False  # the outage is over: however long it was, the name is read
    _read_all(algo)
    assert asked[len(names) :] == ["S1"] and algo._shadow["S1"].open == 100.0
    clock["s"] += 10 * ttr.SHADOW_RETRY_SECONDS
    _read_all(algo)
    assert len(asked) == len(names) + 1


def test_a_failed_read_erases_nothing(logged, monkeypatch, clock):
    algo, names, _ = logged
    now = {
        "days": _days(0.01),
        "figures": {"growth": {"revenue": -0.3}},
    }  # today's bar not there yet
    _daily(monkeypatch, algo, lambda s: now["days"], lambda s: now["figures"])
    _run(algo, names)
    before = algo._shadow["S0"]
    assert before.trend and before.sales_growth == -0.3 and before.open is None
    now |= {"days": [], "figures": None}
    clock["s"] += ttr.SHADOW_RETRY_SECONDS
    _read_all(algo)
    after = algo._shadow["S0"]
    assert (after.trend, after.day_range, after.sales_growth) == (
        before.trend, before.day_range, -0.3,
    )  # fmt: skip


def test_figures_that_werent_answered_are_asked_for_again(logged, monkeypatch, clock):
    algo, names, _ = logged
    now = {"figures": None}
    asked = _daily(monkeypatch, algo, lambda s: _with_open(), lambda s: now["figures"])
    _run(algo, names)
    now["figures"] = {"growth": {"revenue": -0.3}}
    clock["s"] += ttr.SHADOW_RETRY_SECONDS
    _read_all(algo)
    assert algo._shadow["S0"].sales_growth == -0.3 and len(asked) == 2 * len(names)


@pytest.mark.parametrize("later", [10, 16])
def test_a_name_read_before_the_open_is_read_again_after_it(logged, monkeypatch, clock, later):
    """Also when it is only ranked again after the close."""
    algo, names, _ = logged
    asked = _daily(monkeypatch, algo, lambda s: _with_open() if clock["hour"] > 9 else _days())
    _run(algo, names, read=False)
    clock["hour"] = 8
    _read_all(algo)
    clock["s"] += 3600
    _read_all(algo)
    assert len(asked) == len(names)  # nothing more to know before the open
    clock["hour"] = later
    _read_all(algo)
    assert len(asked) == 2 * len(names) and algo._shadow["S0"].open == 100.0


def test_a_new_day_starts_empty(logged, monkeypatch):
    algo, names, _ = logged
    _daily(monkeypatch, algo, lambda s: _days(0.01))
    _run(algo, names)
    assert algo._shadow["S0"].trend
    algo._shadow_day = "2020-01-01"
    assert algo._shadow_today() == {}


def test_a_failing_log_or_read_never_stops_the_scan(logged, monkeypatch):
    algo, names, _ = logged
    said = []
    monkeypatch.setattr(ttr, "log", said.append)
    monkeypatch.setattr(ttr, "shadow_rank", lambda *a: 1 / 0)
    _run(algo, names, read=False)
    assert set(algo.watching) == {"S5", "S4"}
    assert any("shadow ranking not logged: ZeroDivisionError" in s for s in said)


def test_the_loop_goes_on_after_a_failed_read(logged, monkeypatch):
    algo, _names, _ = logged
    said, waits = [], []
    monkeypatch.setattr(ttr, "log", said.append)
    _daily(monkeypatch, algo, RuntimeError("no answer"))
    algo._shadow_today()["S0"] = ttr.ShadowFacts()
    algo.ranked = [ttr.RankCandidate(symbol="S0", scan_rank=0, scan_size=1)]
    monkeypatch.setattr(ttr, "SHADOW_RETRY_SECONDS", 0)

    async def sleep(seconds):
        waits.append(seconds)
        algo._running = len(waits) < 2

    async def go():
        algo._running = True
        await algo._shadow_loop()
        await algo.backend.aclose()

    monkeypatch.setattr(ttr.asyncio, "sleep", sleep)
    asyncio.run(go())
    assert waits == [15, 15] and sum("read failed" in s for s in said) == 2


def test_switched_off_it_logs_and_reads_nothing(logged, monkeypatch):
    algo, names, rows = logged
    monkeypatch.setattr(ttr, "SHADOW_RANK", False)
    asked = _daily(monkeypatch, algo, lambda s: _days())
    _run(algo, names, rounds=2)
    assert rows["top_trade_rate_shadow"] == [] and asked == []


def test_a_backtest_never_runs_it(tmp_path, monkeypatch):
    seen = []

    class Probe(ttr.TopTradeRateAlgo):
        async def run(self):
            seen.append(ttr.SHADOW_RANK)

    monkeypatch.setattr(ttr, "TopTradeRateAlgo", Probe)
    monkeypatch.setattr(ttr, "SHADOW_RANK", True)
    result = runner.run_window({"algo": "top_trade_rate", "data_dir": str(tmp_path), "start": 1.8e9,
                                "end": 1.8e9 + 5, "overrides": {"SHADOW_RANK": True}})  # fmt: skip
    assert result["error"] is None and seen == [False] and ttr.SHADOW_RANK is True
