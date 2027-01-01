"""Futures trend, in shadow: each evening, what the trend rule would hold. It places NO orders.

The rule (``backtest/daily/futures_trend.py``) is daily long/short trend on eight CME micro futures with
USD 170k. It FAILED its test on 2011-2026 history (t 0.60, needed 2.13); this follows it forward on
days nobody had seen. After CME's daily close it fetches each market's contracts from the backend
(``backtest/sources/futures_data.py``, into ``backtest/data/futures``), runs the rule over them and logs the
position of each market, the trades it would make at the next open and its P&L since
``FTREND_START``. No state file: the whole book is worked out again each time from the bars, so a
restart changes nothing. IB can still move a past day's bar, so each day's decision is also written
once to ``backtest/data/futures_shadow/<day>.csv`` and never rewritten: that is the forward record.

Run (backend must be up):
    python backend/algo/futures_trend_algo.py
"""

import asyncio
import os
import sys
from datetime import date, time, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # backend/

from backtest import columnar
from backtest.daily import futures_trend
from backtest.sources import futures_data

from utils import BACKEND_URL, make_logger, now_ny, run_algo

OWNER = "futures_trend"
# FUTURES_DIR is relative to backend/, where ``python -m backtest`` runs; an algo is started from anywhere
BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BACKEND_DIR, futures_data.FUTURES_DIR)
START = os.environ.get("FTREND_START", "2026-12-28")  # the first day the forward P&L counts
CAPITAL = float(os.environ.get("FTREND_CAPITAL", str(futures_trend.CAPITAL)))
RUN_AT = time(17, 30)  # after CME's 17:00 ET close: the day's bar is final
RETRY_SECONDS = 1800.0
TRIES = 4  # then the day is taken as it is: a gap in old history doesn't go away by asking
RECORD_COLUMNS = ["written", "date", "market", "held", "target", "bars_end", "pnl_day"]
CYCLE_SECONDS = 60.0

log = make_logger(OWNER, time_fmt="%m-%d %H:%M:%S")


def last_finished(now) -> date:
    """The latest weekday whose daily futures bar is complete."""
    day = now.date() if now.time() >= RUN_AT else now.date() - timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


def report(
    series: dict,
    bars: dict,
    cutoff: date,
    start: str = START,
    capital: float = CAPITAL,
    record: list | None = None,
):
    """The lines to log for the book as of ``cutoff``'s close; later, unfinished bars are left out.
    ``record`` gets a row per market with bars, for the day's file."""
    end = cutoff.isoformat()
    series = {k: [r for r in rows if r["date"] <= end] for k, rows in series.items()}
    result = futures_trend.book(series, bars, capital)
    lines = []
    for m in futures_trend.MARKETS:
        rows = series.get(m.root)
        if not rows:
            lines.append(f"error [{m.root}] no bars")
            continue
        held = result.positions.get(m.root, 0)
        target = result.pending.get(m.root, held)
        trade = f", at the next open {target - held:+d} -> {target:+d}" if target != held else ""
        stale = f" (bars end {rows[-1]['date']})" if rows[-1]["date"] < end else ""
        warmup = f" (only {len(rows)} days)" if len(rows) < 253 else ""
        lines.append(f"[{m.root}] holds {held:+d}{trade}{stale}{warmup}")
        if record is not None:
            record.append(
                {"date": end, "market": m.root, "held": held, "target": target}
                | {"bars_end": rows[-1]["date"]}
            )
    forward = [p for d, p in zip(result.days, result.pnl, strict=True) if d >= start]
    day = result.pnl[-1] if result.days and result.days[-1] == end else 0.0
    for row in record or []:
        row["pnl_day"] = round(day, 2)  # the whole book's
    lines.append(
        f"shadow P&L after costs: {end} ${day:+,.0f}; since {start} ${sum(forward):+,.0f} "
        f"over {len(forward)} day(s). No orders are placed."
    )
    return lines


class FuturesTrendShadow:
    def __init__(self, base: str = DATA) -> None:
        self.base = base
        self.done: date | None = None
        self.records = os.path.join(os.path.dirname(base), "futures_shadow")
        self.tried: tuple[date | None, int] = (None, 0)

    def work(self, cutoff: date) -> bool:
        """Fetch, then log the book; False when a market's data is incomplete or ends before the
        day, and worth asking again."""
        roots = [m.root for m in futures_trend.MARKETS]
        problems = futures_data.fetch(BACKEND_URL, roots, self.base, say=lambda *_: None)
        for p in problems:
            log(f"error fetching {p}")
        series = {r: futures_data.load_continuous(self.base, r) for r in roots}
        bars = {
            r: {
                c.local_symbol: futures_data.load_bars(self.base, r, c.local_symbol)
                for c in futures_data.load_contracts(self.base, r)
            }
            for r in roots
        }
        rows: list[dict] = []
        for line in report(series, bars, cutoff, record=rows):
            log(line)
        tries = self.tried[1] + 1 if self.tried[0] == cutoff else 1
        self.tried = (cutoff, tries)
        # IB can answer without the day's bar and say nothing of it; the record is written once
        late = [r for r, s in series.items() if s and s[-1]["date"] < cutoff.isoformat()]
        if late:
            log(f"no {cutoff} bar yet: {', '.join(late)}")
        if (problems or late) and tries < TRIES:
            return False
        self.save(cutoff, rows)
        return True

    def save(self, cutoff: date, rows: list[dict]) -> None:
        """The day's decision, the first time only."""
        path = os.path.join(self.records, f"{cutoff.isoformat()}.csv")
        if not rows or columnar.exists(path):
            return
        os.makedirs(self.records, exist_ok=True)
        written = now_ny().isoformat(timespec="seconds")
        columnar.write_rows(path, RECORD_COLUMNS, [{"written": written, **r} for r in rows])

    async def run(self) -> None:
        log(
            f"Futures trend SHADOW: {len(futures_trend.MARKETS)} markets, ${CAPITAL:,.0f}, no orders"
        )
        while True:
            cutoff = last_finished(now_ny())
            wait = CYCLE_SECONDS
            if cutoff != self.done:
                try:
                    if await asyncio.to_thread(self.work, cutoff):
                        self.done = cutoff
                    else:
                        wait = RETRY_SECONDS
                except Exception as e:
                    log(f"error: {type(e).__name__}: {e}")
                    wait = RETRY_SECONDS
            await asyncio.sleep(wait)

    async def flatten_owned(self) -> None:
        log("nothing to close: the shadow holds no positions at the broker")

    async def close(self) -> None:
        pass


def main() -> None:
    run_algo(FuturesTrendShadow(), log)


if __name__ == "__main__":
    main()
