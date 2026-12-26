"""How many shares of a stock are sold short, counted twice a month (FINRA). No IB.

Reads what ``python -m backtest short-interest`` keeps in ``backtest/data/short_interest``: one file per
count, named by its settlement day. FINRA publishes a count about seven trading days later; here it is
known from the tenth on (``KNOWN_AFTER``), so a test on past days never sees one early."""

import os
from datetime import date, timedelta
from functools import lru_cache

from app.core.errors import NotFoundError
from app.core.market_calendar import now_ny
from app.services.fundamentals_service import a_day

FOLDER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "backtest", "data", "short_interest",
)  # fmt: skip
KNOWN_AFTER = 9  # weekdays after the settlement day; a holiday makes it one trading day fewer
HOW = "no short interest yet: run `python -m backtest short-interest` in backend/"
COLUMNS = ["symbol", "short", "average_volume"]


def known_from(settled: str) -> str:
    """The first day on which the count of ``settled`` counts as known."""
    day, left = date.fromisoformat(settled), KNOWN_AFTER + 1
    while left:
        day += timedelta(1)
        left -= day.weekday() < 5
    return day.isoformat()


@lru_cache(maxsize=2048)
def _row(path: str, _modified: float, symbol: str) -> tuple[float, float | None] | None:
    import pyarrow.parquet as pq  # lazy: most processes that import the services never read this

    rows = pq.read_table(path, columns=COLUMNS, filters=[("symbol", "=", symbol)]).to_pylist()
    return (rows[0]["short"], rows[0]["average_volume"]) if rows else None


class ShortInterestService:
    def __init__(self, folder: str = FOLDER) -> None:
        self.folder = folder

    def counts(self) -> list[str]:
        """The settlement days there are, oldest first."""
        try:
            names = os.listdir(self.folder)
        except FileNotFoundError:
            names = []
        days = sorted(n[:-8] for n in names if n.endswith(".parquet") and n[:1].isdigit())
        if not days:
            raise NotFoundError(HOW)
        return days

    def get(self, symbol: str, as_of: str | None = None, periods: int = 6) -> dict:
        """The last ``periods`` counts known on ``as_of`` (default today), newest first."""
        day = a_day(as_of) or now_ny().date().isoformat()
        known = [d for d in self.counts() if known_from(d) <= day][-periods:]
        plain = "".join(c for c in symbol if c.isalnum())  # BRK B, BRK.B -> BRKB (FINRA)
        history: list[dict] = []
        for settled in reversed(known):
            path = os.path.join(self.folder, f"{settled}.parquet")
            row = _row(path, os.stat(path).st_mtime, plain)
            if row:
                short, volume = row
                history.append(
                    {
                        "settled": settled,
                        "short_shares": short,
                        "average_volume": volume,
                        "days_to_cover": short / volume if volume else None,
                    }
                )
        # Only the newest count there is says "now": a stock missing from it isn't listed any more.
        if not history or history[0]["settled"] != known[-1]:
            raise NotFoundError(f"{symbol}: not in the short interest count known on {day}")
        change = None
        if len(history) > 1 and history[1]["short_shares"]:
            change = history[0]["short_shares"] / history[1]["short_shares"] - 1
        return {"symbol": symbol, "as_of": day, **history[0], "change": change, "history": history}


short_interest_service = ShortInterestService()
