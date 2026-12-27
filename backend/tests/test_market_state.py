"""The rebound algos' size by the market's state: from VIX and VIX3M closes before today, for purchases only."""

import asyncio
from datetime import date, datetime, time

import pytest
import rsi_pullback_algo as rsi
import test_low_close_rebound as low
from test_daily_algos_edges import DECIDE, DIP, UP, daily, do, hold, quote, sent
from test_low_close_rebound import algo  # noqa: F401  (its algo with five stocks and a signal)

from utils import BackendClient
from utils import market_state as ms
from utils.market_hours import sessions_before

TODAY = date(2026, 12, 23)
DAYS = sessions_before(TODAY, 3)


def put(broker, vix, ratio, days=DAYS):
    """Three closes of VIX, the last at ``vix``, each ``ratio`` times VIX3M's (None: no VIX3M)."""
    broker.history["VIX"] = [{"date": d, "close": vix} for d in days]
    broker.history["VIX3M"] = [{"date": d, "close": vix / ratio} for d in days] if ratio else []


@pytest.mark.parametrize(
    ("vix", "ratio", "state"),
    [
        (14.99, 0.89, "CALM"),
        (15.0, 0.89, "NORMAL"),
        (14.99, 0.901, "NORMAL"),
        (24.99, 0.99, "NORMAL"),
        (25.0, 0.99, "STRESSED"),
        (14.0, 1.001, "STRESSED"),
        (25.0, 1.001, "CRISIS"),
        (35.0, 0.8, "CRISIS"),
        (12.0, None, "NORMAL"),
        (25.0, None, "STRESSED"),
        (35.0, None, "CRISIS"),
    ],
)
def test_the_states(vix, ratio, state):
    far = dict.fromkeys(DAYS, vix / ratio) if ratio else {}
    assert ms.classify(dict.fromkeys(DAYS, vix), far, DAYS) == state


def test_the_ratio_is_the_mean_of_three_sessions_and_vix_the_last_close():
    vix = dict(zip(DAYS, (40.0, 20.0, 20.0), strict=True))
    far = dict(zip(DAYS, (32.0, 22.0, 22.0), strict=True))  # 1.25, 0.91, 0.91: mean 1.02
    assert ms.classify(vix, far, DAYS) == "STRESSED"
    assert ms.classify({d: vix[d] for d in DAYS[1:]}, far, DAYS) == "NORMAL"  # a hole: VIX alone
    assert ms.classify({d: vix[d] for d in DAYS[:2]}, far, DAYS) is None


def test_the_sessions_before_skip_weekends_and_holidays():
    assert sessions_before(date(2026, 12, 28), 3) == ["2026-12-22", "2026-12-23", "2026-12-24"]


@pytest.mark.parametrize("text", ["1,1,1", "1,1,1,2", "-1,1,1,1", "a,1,1,1"])
def test_a_wrong_setting_stops_the_start(text):
    with pytest.raises(ValueError):
        ms.SizeByState(None, text, print)


def ask(broker, monkeypatch, *days, sizes="0.5,1,1.5,1.5"):
    """(the size on each of ``days``, what was logged) from one SizeByState."""
    said = []

    async def go():
        client = BackendClient(log=said.append, owner="rsi_pullback")
        client.http = broker.client()
        size, out = ms.SizeByState(client, sizes, said.append), []
        for day in days:
            monkeypatch.setattr(ms, "now_ny", lambda d=day: datetime.combine(d, time(10, 0)))
            out.append(await size.today())
        await client.aclose()
        return out

    return asyncio.run(go()), said


def test_todays_bar_isnt_read(broker, monkeypatch):
    put(broker, 14.0, 0.85)
    broker.history["VIX"].append({"date": str(TODAY), "close": 60.0})
    assert ask(broker, monkeypatch, TODAY) == ([0.5], ["market CALM: size x 0.5"])


def test_without_yesterdays_close_the_size_is_the_usual_one(broker, monkeypatch):
    put(broker, 60.0, 1.2, sessions_before(date(2026, 12, 22), 3))
    got = ask(broker, monkeypatch, TODAY)
    assert got == ([1.0], ["market state unknown (no VIX): size x 1"])


def test_one_size_a_day_read_again_the_next(broker, monkeypatch):
    put(broker, 14.0, 0.85)
    broker.history["VIX"].append({"date": str(TODAY), "close": 40.0})
    got, said = ask(broker, monkeypatch, TODAY, TODAY, date(2026, 12, 24))
    assert got == [0.5, 0.5, 1.5] and len(said) == 2


def test_switched_off_it_reads_nothing(broker, monkeypatch):
    monkeypatch.setattr(ms, "read_state", None)  # calling it would fail
    assert ask(broker, monkeypatch, TODAY, sizes="1,1,1,1") == ([1.0], [])


@pytest.mark.parametrize(("vix", "ratio", "shares"), [(14.0, 0.85, 9), (18.0, 0.95, 19), (26.0, 1.1, 29)])  # fmt: skip
def test_rsi_buys_by_the_state_and_sells_all_it_holds(broker, monkeypatch, vix, ratio, shares):
    said = []
    monkeypatch.setattr(rsi, "log", said.append)
    for module in (rsi, ms):
        monkeypatch.setattr(module, "now_ny", lambda: DECIDE)
    monkeypatch.setattr(rsi, "SYMBOLS", ["AA", "OLD"])
    put(broker, vix, ratio)
    broker.history["AA"] = daily([*UP, UP[-1] - 1, UP[-1] - 9])
    broker.history["OLD"] = daily([*DIP, UP[-1] + 3])
    for symbol in rsi.SYMBOLS:
        quote(broker, symbol)
    a = rsi.RsiPullbackAlgo()
    hold(broker, a, "OLD", 20)
    a.held = {"OLD": 3}
    do(broker, a, a._cycle)
    assert sent(broker) == [("OLD", "SELL", 20), ("AA", "BUY", shares)]  # $1,000 / 2,000 / 3,000
    assert sum("market" in line for line in said) == 1


def test_rsi_asks_for_vix_only_when_it_buys(broker, monkeypatch):
    asked = []

    async def answer(_backend, day):
        asked.append(day)
        return "CRISIS"

    monkeypatch.setattr(ms, "read_state", answer)
    for module in (rsi, ms):
        monkeypatch.setattr(module, "now_ny", lambda: DECIDE)
    monkeypatch.setattr(rsi, "SYMBOLS", ["AA"])
    quote(broker, "AA")
    broker.history["AA"] = daily([*UP, UP[-1] + 3])  # no dip
    a = rsi.RsiPullbackAlgo()
    do(broker, a, a._cycle)
    assert asked == []
    a, broker.history["AA"] = rsi.RsiPullbackAlgo(), daily([*UP, UP[-1] - 1, UP[-1] - 9])
    do(broker, a, a._cycle)
    assert asked == [DECIDE.date()] and [s[2] for s in sent(broker)] == [29]


@pytest.mark.parametrize(("vix", "ratio", "shares"), [(21.0, 0.95, 19), (21.0, 1.05, 29), (36.0, 1.2, 29)])  # fmt: skip
def test_low_close_rebound_buys_by_the_state(broker, algo, monkeypatch, vix, ratio, shares):  # noqa: F811
    monkeypatch.setattr(ms, "now_ny", lambda: low.TUE)
    low.market(broker, vix=vix)
    put(broker, vix, ratio, sessions_before(low.TODAY, 3))
    low.cycles(algo, 2)
    assert low.sent(broker) == [("BUY", "BBB", shares), ("BUY", "DDD", shares)]
