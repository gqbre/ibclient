"""scripts/trade_review.py: each closed trade and each passed-over signal with what the stock did around it."""

import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from backtest.data import NY, Bar, DataStore

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import trade_review as review

DAY = "2026-12-28"


def at(hour, minute, second=0):
    return datetime(2026, 12, 28, hour, minute, second, tzinfo=NY)


def bars(path):
    """One bar a minute from 9:30 to 16:00; ``path`` = {minute of day: price}, held until the next."""
    out, price = [], path[570]
    for minute in range(570, 960):
        price = path.get(minute, price)
        start = at(9, 30) + timedelta(minutes=minute - 570)
        out.append(Bar(start.timestamp(), price, price, price, price, 100))
    return out


def trade(side="long", exit=101.0, pnl=9.0):
    return dict(
        symbol="ACME", side=side, shares=10.0, entry_time=at(10, 0, 30).isoformat(),
        exit_time=at(10, 30, 30).isoformat(), entry_price=100.0, exit_price=exit, pnl=pnl, fees=1.0,
    )  # fmt: skip


# up to 104 (10:10), down to 98 (10:20), out at 101; half an hour later 103; SPY up 1% over the hold
ACME = {570: 99.0, 575: 100.0, 610: 104.0, 620: 98.0, 629: 101.0, 650: 103.0, 959: 105.0}
SPY = {570: 500.0, 620: 505.0}


def test_a_trade_with_its_best_and_worst_point_and_what_followed():
    row = review.review_trade(trade(), review.Prices(bars(ACME)), review.Prices(bars(SPY)), "STP")
    assert (row["mfe"], row["mae"], row["gross"], row["gave_back"]) == (40.0, -20.0, 10.0, 30.0)
    assert row["market"] == 10.0  # 1% of $1,000
    assert row["after_pct"] == pytest.approx((103 / 101 - 1) * 100, abs=1e-3)
    assert row["to_close_pct"] == pytest.approx((105 / 101 - 1) * 100, abs=1e-3)
    assert row["day_pct"] == pytest.approx((100 / 99 - 1) * 100, abs=1e-3)
    assert (row["hour"], row["hold_min"], row["stop"]) == (10, 30.0, "STP")


def test_a_short_reads_the_same_moves_the_other_way():
    row = review.review_trade(
        trade("short", pnl=-11.0), review.Prices(bars(ACME)), review.Prices(bars(SPY)), ""
    )
    assert (row["mfe"], row["mae"], row["gross"], row["market"]) == (20.0, -40.0, -10.0, -10.0)
    assert row["after_pct"] < 0


def test_without_bars_a_trade_keeps_its_money_and_no_path():
    row = review.review_trade(trade(), review.Prices([]), review.Prices([]), "")
    assert row["gross"] == 10.0 and "mfe" not in row and row["after_pct"] is None


def fill(exec_id, side, price, when, **extra):
    return dict(
        execId=exec_id, permId=exec_id, orderId=exec_id, symbol="ACME", side=side, shares=10, price=price,
        time=when.isoformat(), orderRef="algo:orb", commission=0.5, secType="STK", **extra,
    )  # fmt: skip


@pytest.fixture
def world(tmp_path):
    executions, logs = tmp_path / "executions", tmp_path / "logs"
    executions.mkdir()
    logs.mkdir()
    (executions / f"{DAY}.json").write_text(
        json.dumps(
            [
                fill("a", "BOT", 100.0, at(10, 0, 30)),
                fill("b", "SLD", 101.0, at(10, 30, 30), stopOrderType="STP"),
            ]
        )
    )
    (logs / "orb_20261228_093000.log").write_text(
        "[10:00:00] [ACME] skip: width 5.00 > 3.00\n"
        "[10:05:00] [ACME] skip: width 6.00 > 3.00\n"
        "[10:06:00] [ACME] filled 10 @ 100\n"
    )
    written = at(10, 6).timestamp()  # an undated line takes the file's last-write date
    os.utime(logs / "orb_20261228_093000.log", (written, written))
    store = DataStore(str(tmp_path / "bars"))
    store.bars = lambda symbol, kind="1min": bars(SPY if symbol == "SPY" else ACME)
    return tmp_path, str(executions), str(logs), store


def test_a_day_is_built_saved_and_read_back(world):
    tmp_path, executions, logs, store = world
    asked = []
    rows = review.build(
        DAY, executions, logs, store, lambda symbols, days: asked.append((symbols, days))
    )
    assert asked == [(["ACME", "SPY"], 1)]
    assert [(r["kind"], r["algo"], r["symbol"]) for r in rows] == [
        ("trade", "orb", "ACME"),
        ("passed", "orb", "ACME"),  # the second skip of the same kind is not another signal
    ]
    assert rows[0]["stop"] == "STP"
    assert rows[1]["after_pct"] == pytest.approx(1.0)  # 100 at 10:00, 101 half an hour on
    out = str(tmp_path / "review")
    review.save(out, DAY, rows)
    back = review.read(out, 5)
    assert [r["kind"] for r in back] == ["trade", "passed"]
    assert (back[0]["mfe"], back[0]["hour"], back[0]["symbol"]) == (40.0, 10.0, "ACME")


def test_the_summary_sums_by_algo_and_leaves_small_groups_out():
    rows = [
        dict(day=f"2026-12-{d}", kind="trade", algo="orb", hour=10.0, net=-1.0, fees=1.0, mfe=5.0)
        for d in ("21", "22", "23")
        for _ in range(10)
    ] + [dict(day="2026-12-23", kind="trade", algo="gap", hour=11.0, net=4.0, fees=1.0)]
    text = review.summary(rows)
    orb = next(line for line in text.splitlines() if line.strip().startswith("orb"))
    assert orb.split()[1:3] == ["30", "-30.00"] and orb.split()[6] == "30", "was ahead, then lost"
    assert "30 trades, net    -30.00" in text
    assert "1 smaller left out" in text
