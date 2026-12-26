"""Short interest (FINRA) and the earnings calendar (IB's scanner): files, services, routes, the loads."""

from datetime import date, datetime

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from backtest import earnings, short_interest
from fastapi.testclient import TestClient

from app.core.errors import NotFoundError
from app.core.market_calendar import NY
from app.services import earnings_service as es
from app.services import short_interest_service as si

HEAD = "|".join(f'"{c}"' for c in (
    "accountingYearMonthNumber", "symbolCode", "issueName", "currentShortPositionQuantity", "averageDailyVolumeQuantity"))  # fmt: skip


def count(**short):
    """A FINRA file. ``Say "hi`` has the stray quotation mark that real names have."""
    rows = [f'"20261130"|"{s}"|"Say "hi"|"{n}"|"{v}"' for s, (n, v) in short.items()]
    return "\n".join([HEAD, *rows]) + "\n"


# ---- short interest


def test_a_stray_quotation_mark_swallows_nothing():
    rows = short_interest.parse(count(AAPL=(100, 50), **{"BRK.B": (7, 0)}, ZZZ=(5, 5)))
    assert rows == [("AAPL", 100.0, 50.0), ("BRKB", 7.0, None), ("ZZZ", 5.0, 5.0)]


def test_a_file_that_cannot_be_read_is_an_error():
    with pytest.raises(ValueError):
        short_interest.parse(HEAD + "\n" + "broken line\n" * 50)


def test_counts_are_due_twice_a_month_off_weekends():
    due = [d.isoformat() for d in short_interest.due(date(2018, 4, 20))]
    assert due == ["2017-12-29", "2018-01-15", "2018-01-31", "2018-02-15", "2018-02-28",
                   "2018-03-15", "2018-03-30", "2018-04-13"]  # fmt: skip


def finra(files, asked):
    def answer(request):
        asked.append(request.url.path[-12:-4])
        body = files.get(asked[-1])
        return httpx.Response(200, text=body) if body else httpx.Response(403, text="AccessDenied")

    return httpx.MockTransport(answer)


@pytest.fixture
def shorts(tmp_path, monkeypatch):
    monkeypatch.setattr(short_interest, "FEWEST", 1)
    monkeypatch.setattr(short_interest, "FIRST", date(2026, 10, 30))
    files = {"20261030": count(AAPL=(100, 50), GONE=(9, 3)), "20261113": count(AAPL=(150, 50)),
             "20261130": count(AAPL=(120, 60), SPY=(5, 1))}  # fmt: skip
    asked, said = [], []

    def load(today):
        return short_interest.update(
            str(tmp_path), today, finra(files, asked), said.append, pause=0
        )

    assert load(date(2026, 12, 14)) == 3
    return si.ShortInterestService(str(tmp_path)), load, asked, said, files


def test_the_load_steps_back_over_a_holiday_and_asks_once(shorts):
    _service, load, asked, _said, files = shorts
    assert asked == ["20261030", "20261113", "20261130"]  # 11-15 is a Sunday
    asked.clear()
    assert load(date(2026, 12, 14)) == 0 and asked == []
    files["20261214"] = count(AAPL=(1, 1))  # as if the 15th were a holiday
    assert load(date(2026, 12, 15)) == 1 and asked == ["20261215", "20261214"]
    asked.clear()
    assert load(date(2026, 12, 15)) == 0 and asked == []


def test_a_count_that_never_came_is_named(shorts):
    _service, load, _asked, said, _files = shorts
    load(date(2026, 12, 28))
    assert "MISSING" not in said[-1]  # settled 12-15: not due to be known yet
    load(date(2026, 12, 29))
    assert said[-1].endswith("MISSING: 2026-12-15")


def test_a_count_is_known_ten_weekdays_later(shorts):
    service = shorts[0]
    assert si.known_from("2026-11-30") == "2026-12-14"
    before, after = service.get("AAPL", "2026-12-13"), service.get("AAPL", "2026-12-14")
    assert (before["settled"], before["short_shares"], before["change"]) == ("2026-11-13", 150, 0.5)
    assert (after["settled"], after["days_to_cover"], after["change"]) == (
        "2026-11-30",
        2,
        pytest.approx(-0.2),
    )
    assert [h["short_shares"] for h in after["history"]] == [120, 150, 100]
    assert len(service.get("AAPL", "2026-12-14", periods=1)["history"]) == 1


def test_a_stock_that_left_is_not_answered_with_its_last_count(shorts):
    service = shorts[0]
    assert service.get("GONE", "2026-11-16")["short_shares"] == 9
    for symbol, day in (("GONE", "2026-12-14"), ("AAPL", "2026-11-01")):
        with pytest.raises(NotFoundError):
            service.get(symbol, day)


# ---- the earnings calendar


class Scanner:
    """The backend's scan route over a made-up calendar: {symbol: (moment, price)}, 50 names at most."""

    def __init__(self, reports):
        self.reports, self.asked, self.fail = reports, 0, 0

    def __call__(self, request):
        self.asked += 1
        if self.fail:
            self.fail -= 1
            return httpx.Response(504, json={"success": False, "detail": "IBKR did not answer"})
        f = dict(x.split("=") for x in request.url.params.get_list("filter"))
        low, high = float(f.get("priceAbove", 0)), float(f.get("priceBelow", 1e9))
        first, last = int(f["nextEarningsDateTimeAbove"]), int(f["nextEarningsDateTimeBelow"])
        names = [s for s, (t, p) in self.reports.items() if first <= t <= last and low <= p <= high]
        return httpx.Response(200, json={"success": True, "data": {"symbols": names[:50]}})


def at(day, hour, minute=0):
    return int(datetime(2027, 1, day, hour, minute, tzinfo=NY).timestamp())


def reports():
    out = {f"PRE{n}": (at(28, 9, 30), 5 + n) for n in range(120)}  # 09:30 sharp: "before the open"
    out |= {f"POST{n}": (at(28, 16), 1.5 * n + 0.2) for n in range(130)}
    return out | {"EARLY": (at(28, 6, 45), 60), "NOON": (at(28, 12), 9), "LATE": (at(28, 16, 5), 200),
                  "BRK B": (at(29, 7), 480), "NEXT": (at(29, 16), 3)}  # fmt: skip


@pytest.fixture
def saved(tmp_path, monkeypatch):
    now = {"t": datetime(2027, 1, 20, 18, 0, tzinfo=NY)}
    monkeypatch.setattr(earnings, "now_ny", lambda: now["t"])
    monkeypatch.setattr(es, "now_ny", lambda: now["t"])
    monkeypatch.setattr(earnings, "FEWEST", 200)
    scanner = Scanner(reports())

    def record():
        return earnings.record(
            "http://test", str(tmp_path), 12, httpx.MockTransport(scanner), lambda _: None, wait=0
        )

    return es.EarningsService(str(tmp_path)), record, scanner, now


def test_everybody_is_found_though_a_scan_names_fifty(saved):
    service, record, scanner, _now = saved
    assert record() == len(reports())
    days = service.calendar(days=12)["days"]
    assert {d: {w: len(s) for w, s in x.items()} for d, x in days.items()} == {
        "2027-01-28": {"before the open": 121, "during the day": 1, "after the close": 131},
        "2027-01-29": {"before the open": 1, "after the close": 1},
    }
    assert scanner.asked < 60


def test_a_slow_scanner_is_asked_again_and_a_dead_one_saves_nothing(saved, tmp_path):
    _service, record, scanner, _now = saved
    scanner.fail = 2
    record()
    first = sorted(tmp_path.iterdir())
    for p in first:
        p.unlink()
    scanner.fail = 10**6
    with pytest.raises(earnings.Unanswered):
        record()
    scanner.fail, scanner.reports = 0, {}  # IB's nightly maintenance: every scan is empty
    with pytest.raises(earnings.Unanswered, match="only 0"):
        record()
    assert list(tmp_path.iterdir()) == []


def test_the_next_results(saved):
    service, record, _scanner, now = saved
    record()
    got = service.next("PRE3")
    assert (got["date"], got["when"], got["days_away"], got["taken"]) == (
        "2027-01-28", "before the open", 8, "2027-01-20")  # fmt: skip
    assert service.next("BRK.B")["date"] == "2027-01-29"
    unknown = service.next("NOBODY")
    assert unknown["date"] is None and unknown["horizon"] == "2027-01-29"
    with pytest.raises(NotFoundError):  # asked for that day: the calendar came after its close
        service.next("PRE3", "2027-01-20")
    assert service.next("PRE3", "2027-01-21")["days_away"] == 7
    now["t"] = datetime(2027, 1, 28, 8, 0, tzinfo=NY)
    with pytest.raises(NotFoundError, match="of 2027-01-20"):  # eight days old
        service.next("PRE3")


def test_results_that_are_out_are_not_the_next_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(es, "now_ny", lambda: datetime(2027, 1, 29, 12, 0, tzinfo=NY))
    rows = {
        "symbol": ["OUT", "TODAY"],
        "date": ["2027-01-28", "2027-01-29"],
        "when": ["after the close"] * 2,
    }
    pq.write_table(pa.table(rows), tmp_path / "2027-01-27.parquet")
    service = es.EarningsService(str(tmp_path))
    assert service.next("OUT")["date"] is None and service.next("TODAY")["days_away"] == 0


# ---- routes and the simulator


def test_the_routes(shorts, saved, monkeypatch):
    from main import app

    saved[1]()
    monkeypatch.setattr(si.short_interest_service, "folder", shorts[0].folder)
    monkeypatch.setattr(es.earnings_service, "folder", saved[0].folder)
    http = TestClient(app, base_url="http://localhost")  # no lifespan: no IB
    got = http.get("/short-interest/aapl", params={"as_of": "2026-12-14", "periods": 2}).json()[
        "data"
    ]
    assert got["short_shares"] == 120 and len(got["history"]) == 2
    assert http.get("/short-interest/NOPE").status_code == 404
    assert http.get("/earnings/NOON").json()["data"]["when"] == "during the day"
    assert list(http.get("/earnings/", params={"days": 8}).json()["data"]["days"]) == ["2027-01-28"]
    assert http.get("/earnings/AAPL", params={"as_of": "soon"}).status_code == 400


def test_the_simulator_knows_only_what_was_known(shorts, monkeypatch):
    from backtest.server import SimBackend

    sim = SimBackend.__new__(SimBackend)
    now = datetime(2026, 12, 11, 10, 0, tzinfo=NY).timestamp()
    for params in ({}, {"as_of": "2026-12-31"}):
        assert (
            sim._company(shorts[0].get, "aapl", params, now, "periods")["settled"] == "2026-11-13"
        )
