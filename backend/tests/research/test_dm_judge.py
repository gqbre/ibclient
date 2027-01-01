"""research/judges/dm_judge.py (R126, R127): its shipped rule decides as the algo does, sees no future price, and its
stand-in series and pass rule are right."""

import asyncio
import random
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "research" / "judges"))
import dm_judge as judge
from backtest.daily import engine as daily
from backtest.daily import strategies as daily_strategies


def market(n=900, seed=3):
    rng = random.Random(seed)
    first = date(2010, 1, 4)
    days = [d for i in range(2 * n) if (d := first + timedelta(days=i)).weekday() < 5][:n]
    prices = {}
    for symbol, drift, vol in (
        ("AAA", 3e-4, 0.010),
        ("BBB", 3e-4, 0.011),
        ("IEF", 1e-4, 0.004),
        ("BIL", 5e-5, 0.0),
    ):
        level, out = 100.0, []
        for _ in days:
            level *= 1 + rng.gauss(drift, vol)
            out.append(level)
        prices[symbol] = out
    prices[judge.TBILLS] = prices["BIL"]
    return days, prices


def held(strategy, days, prices, start):
    """What ``strategy`` holds after each day's decision."""
    out = []

    def spy(ctx):
        target = strategy(ctx)
        out.append((ctx.today, tuple(sorted(target))))
        return target

    daily.backtest(days, prices, spy, start=start, schedule="daily", cost_bps=7)
    return out


def test_one_window_is_the_backtesters_own_dual_momentum():
    days, prices = market()
    runs = [
        daily.backtest(days, prices, s, start=days[300], schedule="daily", cost_bps=7)
        for s in (
            judge.rule("AAA", "BBB", windows=(252,), margin=0.005),
            daily_strategies.dual_momentum(risk=("AAA", "BBB"), lookback=252, margin=0.005),
        )
    ]
    assert sum(runs[0].turnover) > 4  # it did rotate
    assert runs[0].returns == pytest.approx(runs[1].returns, abs=1e-12)


def test_the_shipped_decision_is_the_algos(monkeypatch):
    import etf_dual_momentum_algo as dm

    monkeypatch.setattr(dm, "RISK_SYMBOLS", ["SCHX", "EFA"])
    monkeypatch.setattr(dm, "DEFENSIVE_SYMBOL", "IEF")
    monkeypatch.setattr(dm, "CASH_PROXY", "BIL")
    monkeypatch.setattr(dm, "SWITCH_MARGIN", 0.01)
    rng = random.Random(1)

    async def compare():
        algo = dm.EtfDualMomentumAlgo()
        for _ in range(300):
            score = {s: rng.uniform(-0.03, 0.03) for s in ("SCHX", "EFA", "IEF", "BIL")}

            async def momentum(symbol, score=score):
                return score[symbol]

            algo._momentum = momentum
            for holding in (None, "SCHX", "EFA", "IEF"):
                algo.holding = holding
                mine = judge.decide(score, holding, "SCHX", ["SCHX", "EFA"], judge.SHIPPED)
                assert mine == await algo._pick_target(), (score, holding)
        await algo.close()

    asyncio.run(compare())


@pytest.mark.parametrize("name", ["shipped", *judge.CANDIDATES])
def test_no_decision_uses_a_later_price(name):
    days, prices = market()
    changes = judge.CANDIDATES.get(name, {})
    whole = held(judge.rule("AAA", "BBB", **changes), days, prices, days[300])
    cut = {s: p[:600] for s, p in prices.items()}
    part = held(judge.rule("AAA", "BBB", **changes), days[:600], cut, days[300])
    assert part == whole[: len(part)] and len({h for _, h in whole}) > 1


def test_monthly_changes_only_on_a_months_first_session():
    days, prices = market()
    seen = held(judge.rule("AAA", "BBB", monthly=True), days, prices, days[300])
    changed = [i for i in range(1, len(seen)) if seen[i][1] != seen[i - 1][1]]
    assert changed and all(seen[i][0].month != seen[i - 1][0].month for i in changed)


def test_safe_leaves_weak_bonds_for_t_bills():
    v = judge.SHIPPED | {"safe": True}
    score = {"AAA": -0.10, "BBB": -0.12, "IEF": -0.05, "BIL": 0.02}
    risk = ["AAA", "BBB"]
    assert judge.decide(score, "AAA", "AAA", risk, judge.SHIPPED) == "IEF"
    assert judge.decide(score, "AAA", "AAA", risk, v) == judge.TBILLS
    near = score | {"IEF": 0.025}  # inside the margin: the bond or bill held stays
    assert judge.decide(near, judge.TBILLS, "AAA", risk, v) == judge.TBILLS
    assert judge.decide(near, "AAA", "AAA", risk, v) == "IEF"


def test_stand_ins_earn_their_yield_and_meet_the_fund():
    days = [date(2000, 1, 1) + timedelta(days=i) for i in range(366)]
    bond = judge.bond_index([5.0] * 366, days)
    assert bond[-1] == pytest.approx(1.05, abs=0.002)
    up = judge.bond_index([5.0, 6.0], days[:2])
    assert -0.075 < up[-1] - 1 < -0.06  # a point on 8.5 years costs about 6.7 years of duration
    bill = judge.bill_index([5.0] * 366, days)
    assert bill[-1] == pytest.approx(1.0514 * (1 - judge.BIL_FEE), abs=0.002)
    assert judge.splice([None, None, 50.0, 51.0], [1.0, 1.1, 1.2, 9.9]) == pytest.approx(
        [50 / 1.2, 55 / 1.2, 50.0, 51.0]
    )
    known = {days[1]: 3.0, days[3]: 4.0}
    assert judge.carried(known, days[:5]) == [None, 3.0, 3.0, 4.0, 4.0]


def result(returns):
    days = [date(2020, 1, 1) + timedelta(days=i) for i in range(len(returns))]
    zero = [0.0] * len(returns)
    return daily.Result(days, list(returns), zero, zero)


def test_the_pass_rule_needs_every_condition():
    old = result([0.001, -0.002] * 40)
    new = result([0.002, -0.001] * 40)
    assert all(
        judge.conditions(new, old, (new, old), (new, old), [(1, 0), (1, 0), (0, 1)]).values()
    )
    lucky = result([0.001, -0.002] * 39 + [0.05, -0.002])  # one day carries it
    got = judge.conditions(lucky, old, (lucky, old), (old, lucky), [(1, 0), (0, 1)])
    assert got["more total return"] and got["ahead before costs"]
    assert not got["ahead without the best day"] and not got["ahead in the first half"]
    assert not got["ahead at 1.5 x costs"] and not got["Sharpe up on most pairs"]
    t, df = judge.monthly_t(new, old)
    assert t > 2 and df == 2


def test_ib_bars_are_read_with_the_split_repaired(monkeypatch):
    """IB leaves SCHX's 2022 split out of the bars before it; only those days are divided."""
    days = [date(2022, 2, 10), date(2022, 2, 11)]

    def rows(path):
        closes = [32.0, 16.4] if path.endswith("SCHX.csv") else [100.0, 101.0]
        return [{"date": d.isoformat(), "close": c} for d, c in zip(days, closes, strict=True)]

    monkeypatch.setattr(judge.columnar, "dict_rows", rows)
    got, prices = judge.ib_panel("x")
    assert got == days
    assert prices["SCHX"] == prices["raw:SCHX"] == [16.0, 16.4]
    assert prices["SPY"] == [100.0, 101.0]
