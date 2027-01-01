"""The futures trend rule (backtest/daily/futures_trend.py) and its shadow (algo/futures_trend_algo.py)."""

import os
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import futures_trend_algo as algo
from backtest import columnar
from backtest.daily import futures_trend as ft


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


def test_the_markets_have_the_contracts_own_multipliers():
    """Dollars per point, as IB's contract details give them (contracts.json)."""
    assert {m.root: m.multiplier for m in ft.MARKETS} == {
        "MES": 5, "M2K": 5, "10Y": 1000, "MGC": 10, "SIL": 1000, "MCL": 100, "M6E": 12500, "M6A": 10000,
    }  # fmt: skip
    assert ft.IDM == 1.5 and ft.CAPITAL == 170_000


def _shadow(monkeypatch, tmp_path, rows, problems):
    """The nightly job over ``rows`` for MES alone: no other market has a saved series."""
    lines: list[str] = []
    monkeypatch.setattr(algo, "log", lines.append)
    monkeypatch.setattr(algo.futures_data, "fetch", lambda *a, **k: list(problems))
    base = str(tmp_path / "futures")
    os.makedirs(os.path.join(base, "MES"))
    columnar.write_rows(
        os.path.join(base, "MES", "continuous.csv"),
        algo.futures_data.SERIES_COLUMNS,
        [{k: 0 for k in algo.futures_data.SERIES_COLUMNS} | r | {"contract": "A"} for r in rows],
    )
    return algo.FuturesTrendShadow(base), lines


def test_the_days_decision_is_written_once_and_missing_markets_dont_stop_it(monkeypatch, tmp_path):
    rows = _rows(300, 1.0)
    cutoff = date.fromisoformat(rows[-1]["date"])
    shadow, lines = _shadow(monkeypatch, tmp_path, rows, [])
    assert shadow.work(cutoff) is True
    assert "error [M2K] no bars" in lines and lines[0].startswith("[MES] holds")
    path = str(tmp_path / "futures_shadow" / f"{cutoff}.csv")
    first = list(columnar.dict_rows(path))
    assert [(r["market"], r["date"]) for r in first] == [("MES", cutoff.isoformat())]
    # a restart, with the past revised: the record of the day stays
    revised = algo.FuturesTrendShadow(shadow.base)
    monkeypatch.setattr(algo, "CAPITAL", 10 * ft.CAPITAL)
    assert revised.work(cutoff) is True
    assert list(columnar.dict_rows(path)) == first


def test_incomplete_data_is_asked_again_a_few_times_then_taken_as_it_is(monkeypatch, tmp_path):
    rows = _rows(300, 1.0)
    cutoff = date.fromisoformat(rows[-1]["date"])
    shadow, lines = _shadow(monkeypatch, tmp_path, rows, ["MES: roll A -> B: no shared day"])
    path = str(tmp_path / "futures_shadow" / f"{cutoff}.csv")
    assert [shadow.work(cutoff) for _ in range(algo.TRIES - 1)] == [False] * (algo.TRIES - 1)
    assert not columnar.exists(path)
    assert shadow.work(cutoff) is True and columnar.exists(path)
    assert "error fetching MES: roll A -> B: no shared day" in lines


def test_a_day_whose_bar_is_not_there_yet_is_asked_again_before_it_is_recorded(
    monkeypatch, tmp_path
):
    rows = _rows(300, 1.0)
    cutoff = date.fromisoformat(rows[-1]["date"]) + timedelta(days=1)  # IB has no bar for it yet
    shadow, lines = _shadow(monkeypatch, tmp_path, rows, [])
    path = str(tmp_path / "futures_shadow" / f"{cutoff}.csv")
    assert [shadow.work(cutoff) for _ in range(algo.TRIES - 1)] == [False] * (algo.TRIES - 1)
    assert not columnar.exists(path)
    assert f"no {cutoff} bar yet: MES" in lines
    assert shadow.work(cutoff) is True and columnar.exists(path)  # a holiday: taken as it is
