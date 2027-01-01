"""Top trade rate's pullback rule (utils/pullback.py): the chart's conditions, the company score, and a
whole day through the simulated backend."""

import json
from datetime import date, datetime, time, timedelta

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from backtest.bars import DataStore
from backtest.sim import runner
from backtest.sources import fetch

from app.core.market_calendar import NY
from utils import company_score, pullback

ADR = 2.0
NOW = datetime(2026, 11, 10, 10, 30, 5, tzinfo=NY)


def chart(closes: list[float], start=datetime(2026, 11, 10, 9, 30, tzinfo=NY)) -> list[dict]:
    """One 1-minute bar per close, each a narrow one."""
    return [
        {
            "date": str(start + timedelta(minutes=i)),
            "open": c,
            "high": c + 0.05,
            "low": c - 0.05,
            "close": c,
            "volume": 1000,
        }
        for i, c in enumerate(closes)
    ]


# up from 50 to 51, back to the average, then a new high over the last three 5-minute bars
TURN = [50 + i * 0.04 for i in range(25)] + [50.9 - i * 0.02 for i in range(25)] + [50.45] * 5
BREAK = [*TURN, 50.6, 50.7, 50.8, 50.95, 51.05]


def test_the_signal_wants_a_pullback_that_turns_up():
    found = pullback.signal(chart(BREAK), ADR, NOW)
    assert found and found.price == pytest.approx(51.05) and 50 < found.vwap < found.price
    assert pullback.signal(chart(TURN + [50.45] * 5), ADR, NOW) is None, "no new high"
    climb = [50.0] * 10 + [50 + i * 0.1 for i in range(50)]
    assert pullback.signal(chart(climb), 0.4, NOW) is None, "never came back to VWAP"
    assert pullback.signal(chart(BREAK[:15]), ADR, NOW) is None, (
        "three bars and a trigger need four"
    )
    below_open = [52.0, *BREAK[1:]]
    assert pullback.signal(chart(below_open), ADR, NOW) is None, "under today's open"


def test_an_unfinished_bar_is_not_read():
    spike = chart([*BREAK, 60.0, 60.0])  # 10:30 and 10:31, in the bar still forming
    assert pullback.signal(spike, ADR, NOW + timedelta(minutes=1)) == pullback.signal(
        chart(BREAK), ADR, NOW
    )


def test_the_daily_range_uses_finished_days_only():
    days = [
        {"date": f"202611{d:02d}", "high": 11.0, "low": 9.0, "close": 10.0, "volume": 100}
        for d in range(1, 16)
    ]
    days[-1]["high"] = 100.0  # today's
    assert pullback.daily_range(days, "20261115") == (2.0, 1000.0)
    assert pullback.daily_range(days[:5], "20261115") is None


def company(
    cik, revenue, year_ago, income, cash_flow, shares, shares_ago, cash=100.0, assets=1000.0
):
    rows = []
    for year, sales, count in ((2025, year_ago, shares_ago), (2026, revenue, shares)):
        for q, (start, end) in enumerate(
            (("01-01", "03-31"), ("04-01", "06-30"), ("07-01", "09-30"), ("10-01", "12-31"))
        ):
            if year == 2026 and q == 3:
                continue
            span = (f"{year}-{start}", f"{year}-{end}")
            for item, tag, value in (
                ("revenue", "Revenues", sales),
                ("net_income", "NetIncomeLoss", income),
                ("operating_cash", "NetCashProvidedByUsedInOperatingActivities", cash_flow),
                ("shares_diluted", "WeightedAverageNumberOfDilutedSharesOutstanding", count),
            ):
                unit = "shares" if item == "shares_diluted" else "USD"
                rows.append((cik, item, tag, unit, *span, float(value), f"{year}-11-01", "10-Q"))
    for item, tag, value in (
        ("cash", "CashAndCashEquivalentsAtCarryingValue", cash),
        ("assets", "Assets", assets),
    ):
        rows.append((cik, item, tag, "USD", "", "2026-09-30", float(value), "2026-11-01", "10-Q"))
    return rows


@pytest.fixture
def figures(tmp_path):
    rows = (
        company(1, 130, 100, 40, 50, 100, 100)  # growing, profitable
        + company(2, 101, 100, 5, 5, 105, 100)
        + company(3, 70, 100, -30, -40, 140, 100, cash=10)  # less cash than it burned
        + company(4, 110, 100, 10, 10, 101, 100)
    )
    names = ("cik", *company_score.COLUMNS)
    pq.write_table(
        pa.table({n: list(c) for n, c in zip(names, zip(*rows, strict=True), strict=True)}),
        tmp_path / "facts.parquet",
    )
    symbols = {s: {"cik": i, "name": s} for i, s in enumerate(("GOOD", "MEH", "BURN", "FAIR"), 1)}
    (tmp_path / "index.json").write_text(json.dumps({"symbols": symbols}))
    return str(tmp_path)


def test_the_better_company_scores_higher_and_a_cash_burner_not_at_all(figures):
    scores = company_score.Scores("2026-11-10", figures)
    good, fair, meh = (scores.of(s) for s in ("GOOD", "FAIR", "MEH"))
    assert good > fair > meh and good >= scores.middle > meh
    assert scores.of("BURN") is None and scores.of("NOSUCH") is None
    assert company_score.Scores("2026-01-01", figures).of("GOOD") is None, "nothing filed yet"


def loosen(monkeypatch):
    """Made-up prices rarely meet every condition at once: keep the turn, loosen the rest."""

    class Every:
        middle = 0.0

        def of(self, symbol):
            return 1.0

    monkeypatch.setattr(company_score, "for_day", lambda *_: Every())
    loose = {"MIN_RVOL": 0.0, "NEAR_VWAP": 9.0, "STRETCHED": 9.0, "MIN_DOLLAR_VOLUME": 0}
    for name, value in loose.items():
        monkeypatch.setattr(pullback, name, value)


def simulate(tmp_path, day_of, seed, **trouble):
    store = DataStore(str(tmp_path))
    names = ["SPY", "QQQ", "TSLA", "NVDA", "AMD", "META", "AAA", "BBB"]
    fetch.generate(store, names, 20, day_of, seed=seed, say=lambda _: None)
    label, start, end = runner.windows(store, day_of, day_of, (time(9, 25), time(16, 5)), False)[0]
    task = {
        "algo": "top_trade_rate",
        "data_dir": store.root,
        "label": label,
        "start": start,
        "end": end,
    }
    return runner.run_window(task | {"overrides": {"RULE": "pullback", **trouble}})


@pytest.mark.parametrize("day_of", [date(2026, 11, 10), date(2026, 12, 24)])
def test_a_simulated_day_buys_with_a_stop_and_is_flat_by_the_close(tmp_path, monkeypatch, day_of):
    loosen(monkeypatch)
    result = simulate(tmp_path, day_of, 7)

    assert result["error"] is None, result["error"]
    assert (result["open"], result["working"]) == ([], []), "flat at the close, no order left"
    trades = result["trades"]
    assert 0 < len(trades) <= pullback.MAX_TRADES_A_DAY
    assert len({t["symbol"] for t in trades}) == len(trades), "one a stock a day"
    for t in trades:
        assert t["ref"] == "algo:top_trade_rate" and t["side"] == "long"
        assert t["shares"] * t["entry_price"] <= pullback.NOTIONAL * 1.01
        assert datetime.fromisoformat(t["entry_time"]).time() >= pullback.FIRST_ENTRY


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_nothing_is_left_behind_when_requests_fail_and_it_restarts(tmp_path, monkeypatch, seed):
    loosen(monkeypatch)
    result = simulate(
        tmp_path,
        date(2026, 11, 10),
        seed,
        **{"sim.seed": seed, "sim.fail": 0.05, "sim.restarts": 2},
    )

    assert result["error"] is None, result["error"]
    assert result["starts"] == 3 and result["failed"] >= 10, (
        "nothing went wrong: this day tests nothing"
    )
    assert (result["open"], result["working"]) == ([], [])
    for t in result["trades"]:
        assert t["side"] == "long" and t["shares"] * t["entry_price"] <= pullback.NOTIONAL * 1.02
