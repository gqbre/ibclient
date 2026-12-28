"""The futures trend rule (backtest/futures_trend.py) and its shadow (algo/futures_trend_algo.py)."""

import os
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import futures_trend_algo as algo
from backtest import futures_trend as ft


def test_forecast_is_full_long_on_a_steady_rise_and_its_mirror_on_a_fall():
    rise = [float(i + (i % 2) * 0.2) for i in range(300)]
    assert ft.forecast(rise) == 1.0
    assert ft.forecast([-x for x in rise]) == -1.0
    # fewer than 253 closes: the 252-session move can't count
    assert ft.forecast(rise[:200]) == 2 / 3


def _rows(n, step):
    day, out = date(2025, 1, 1), []
    while len(out) < n:
        if day.weekday() < 5:
            i = len(out)
            px = 1000 + step * i + (i % 2) * 2
            out.append(
                {"date": day.isoformat(), "contract": "A", "open": px, "close": px, "adj_close": px}
            )
        day += timedelta(days=1)
    return out


def test_report_says_what_it_holds_and_leaves_an_unfinished_day_out():
    rows = _rows(300, 1.0)
    cutoff = date.fromisoformat(rows[-2]["date"])
    lines = algo.report({"MES": rows}, {"MES": {}}, cutoff, start=rows[-5]["date"])
    assert lines[0].startswith("[MES] holds +") and "bars end" not in lines[0]
    assert "error [M2K] no bars" in lines
    assert "over 4 day(s). No orders are placed." in lines[-1]
    held = ft.book({"MES": rows[:-1]}, {"MES": {}}).positions["MES"]
    assert lines[0] == f"[MES] holds {held:+d}" and held > 0


def test_report_names_a_market_whose_bars_are_old():
    rows = _rows(100, -1.0)
    lines = algo.report({"MES": rows}, {"MES": {}}, date(2026, 6, 1))
    assert lines[0] == f"[MES] holds +0 (bars end {rows[-1]['date']}) (only 100 days)"


def test_the_day_is_finished_after_1730_on_weekdays():
    def at(day, hour, minute=0):
        return algo.last_finished(
            datetime(2027, 1, day, hour, minute, tzinfo=ZoneInfo("America/New_York"))
        )

    assert at(5, 17, 29) == date(2027, 1, 4)
    assert at(5, 17, 30) == date(2027, 1, 5)
    assert at(10, 20) == date(2027, 1, 8)  # Sunday evening: Friday
    assert at(4, 9) == date(2027, 1, 1)


def test_its_data_folder_does_not_depend_on_where_it_was_started():
    base = algo.FuturesTrendShadow().base
    assert os.path.isabs(base)
    assert base == os.path.join(algo.BACKEND_DIR, "backtest", "data", "futures")
    assert os.path.basename(algo.BACKEND_DIR) == "backend"
