"""Saves the earnings calendar IB's scanner knows: ``python -m backtest earnings`` (the backend must be up).

The scanner names at most 50 stocks a request and shows no dates, but it filters by the time of the next
results. So each day is asked for as a window of time, and a window that comes back full is halved until
it isn't. Most companies only say "before the open" or "after the close", which IB files under exactly
09:30 and 16:00: hundreds share one second there, and those are told apart by price instead."""

import os
from collections.abc import Callable
from datetime import date, datetime, time, timedelta
from time import sleep

import httpx

from app.core.market_calendar import NY, now_ny
from app.services.earnings_service import FOLDER

SCAN = "/watchlist/scan/SCAN_nextEarningsDateTime_ASC"
FULL = 50  # names a scan returns at most
AHEAD = 60  # days
HIGHEST = 1e7  # $ a share: nothing costs more
OPEN, CLOSE = time(9, 30), time(16, 0)
NARROW = 60  # seconds: names that share a minute are told apart by price
TRIES, RETRY_S = 4, 5.0  # IB's scanner is slow at times
FEWEST = 300  # companies in 60 days: fewer means the scanner isn't answering properly


class Unanswered(RuntimeError):
    """A scan failed: a calendar with a hole would say "no results expected"."""


class Calendar:
    def __init__(self, http: httpx.Client, wait: float = RETRY_S) -> None:
        self.http, self.wait, self.asked = http, wait, 0

    def _scan(self, first: int, last: int, prices: tuple[float, float] | None = None) -> set[str]:
        filters = [f"nextEarningsDateTimeAbove={first}", f"nextEarningsDateTimeBelow={last}"]
        if prices:
            filters += [f"priceAbove={prices[0]:.4f}", f"priceBelow={prices[1]:.4f}"]
        for attempt in range(TRIES):
            if attempt:
                sleep(self.wait * attempt)
            self.asked += 1
            r = self.http.get(SCAN, params={"limit": FULL, "filter": filters})
            if r.status_code == 200:
                return set(r.json()["data"]["symbols"])
        raise Unanswered(f"{r.status_code} {r.text[:200]}")

    def _by_price(self, first: int, last: int, low: float, high: float) -> set[str]:
        names = self._scan(first, last, (low, high))
        if len(names) < FULL or high - low < 0.01:
            return names
        middle = round((max(low, 0.5) * high) ** 0.5, 4)  # halves in proportion
        return self._by_price(first, last, low, middle) | self._by_price(first, last, middle, high)

    def window(self, first: int, last: int) -> set[str]:
        """Who reports between two moments (epoch seconds, both included)."""
        names = self._scan(first, last)
        if len(names) < FULL:
            return names
        if last - first < NARROW:
            return self._by_price(first, last, 0.0, HIGHEST)
        middle = (first + last) // 2
        return self.window(first, middle) | self.window(middle + 1, last)

    def day(self, day: date) -> dict[str, str]:
        """{symbol: part of the day}."""
        midnight, opens, closes = (
            int(datetime.combine(day, t, NY).timestamp()) for t in (time(0), OPEN, CLOSE)
        )
        if not self._scan(midnight, midnight + 86_399):
            return {}
        before = self.window(midnight, opens - 1) | self.window(opens, opens)
        during = self.window(opens + 1, closes - 1)
        after = self.window(closes, closes) | self.window(closes + 1, midnight + 86_399)
        return (
            dict.fromkeys(during, "during the day")
            | dict.fromkeys(after, "after the close")
            | dict.fromkeys(before, "before the open")
        )


def record(
    backend: str,
    folder: str = FOLDER,
    ahead: int = AHEAD,
    transport: httpx.BaseTransport | None = None,
    say: Callable[[str], None] = print,
    wait: float = RETRY_S,
) -> int:
    """Asks for the next ``ahead`` days and saves them under today's date."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    now, rows = now_ny(), {}
    with httpx.Client(base_url=backend, timeout=60, transport=transport) as http:
        calendar = Calendar(http, wait)
        for n in range(1, ahead + 1):
            day = now.date() + timedelta(n)
            for symbol, part in calendar.day(day).items():
                rows.setdefault(symbol, (day.isoformat(), part))
    if len(rows) < FEWEST:
        raise Unanswered(f"only {len(rows)} companies in {ahead} days")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{now.date()}.parquet")
    names = sorted(rows)
    table = pa.table(
        {"symbol": names, "date": [rows[s][0] for s in names], "when": [rows[s][1] for s in names]}
    )
    pq.write_table(table, path + ".tmp", compression="zstd")
    os.replace(path + ".tmp", path)
    say(
        f"earnings calendar: {len(rows)} companies in the next {ahead} days ({calendar.asked} scans)"
    )
    return len(rows)
