"""Fills the news feed (``core/news_feed.py``) from every source.

- **IB** (Dow Jones, Briefing.com): taken from the headline reads this backend makes anyway (the news algo's), so it
  costs no request. Only headlines stamped within the last ``LIVE`` count as new.
- **SEC** (8-K, 6-K, Schedule 13D about listed companies): polled here, every ``SEC_EVERY_S``. Needs
  ``SEC_USER_AGENT``; ``NEWS_FEED_SEC=0`` turns it off.

Headlines are scored by FinBERT here, once, where the model can be loaded; a filing's title says nothing to it.
"""

import asyncio
import logging
import os
from datetime import datetime, timedelta

from app.core.errors import ModelUnavailableError
from app.core.market_calendar import now_ny
from app.core.news_feed import feed
from app.services.news_analysis_service import news_analysis_service

log = logging.getLogger(__name__)

LIVE = timedelta(minutes=10)
SEC_EVERY_S = 30.0
SEC_FIRST = timedelta(hours=1)  # how far back the first look goes
SEC_OVERLAP = timedelta(minutes=10)  # a filing can be listed a while after its acceptance time
SCORE_BATCH = 32


class NewsFeedService:
    def __init__(self) -> None:
        self.sec_on = False
        self.sec_ok: str | None = None  # New York time of the last good look
        self.sec_error: str | None = None
        self._since: datetime | None = None
        self._scored = 0  # seq up to which items have been through FinBERT

    def note_headlines(self, symbol: str, rows: list[dict]) -> None:
        """Rows of ``news_service.get_headlines``: the new ones join the feed."""
        now = now_ny()
        for row in sorted(rows, key=lambda r: r["time"]):
            try:
                at = datetime.fromisoformat(row["time"])
            except ValueError:
                continue
            if at.tzinfo and now - at <= LIVE:
                feed.add(symbol, row["providerCode"], row["articleId"], row["headline"], at)

    async def poll_sec(self, edgar) -> int:
        """One look at the SEC's latest filings; how many were new."""
        first = self._since is None
        since = self._since or now_ny() - SEC_FIRST
        added = 0
        for filing in await edgar.filings(since):
            e = filing.event
            # backlog: it was there before we looked, so its arrival time says nothing
            if feed.add(e.symbol, e.source, e.id, e.title, e.time, backlog=first):
                added += 1
        self._since = max(since, now_ny() - SEC_OVERLAP)
        return added

    async def score(self) -> None:
        todo = [
            i for i in feed.since(self._scored, limit=10_000) if not i["source"].startswith("SEC")
        ]
        newest = feed.seq
        for at in range(0, len(todo), SCORE_BATCH):
            batch = todo[at : at + SCORE_BATCH]
            tones = await news_analysis_service.tones([i["title"] for i in batch])
            for item, tone in zip(batch, tones, strict=True):
                item["tone"] = tone
        self._scored = newest

    async def run(self) -> None:
        """The backend's background task."""
        if os.environ.get("NEWS_FEED", "1") == "0":
            return
        contact = os.environ.get("SEC_USER_AGENT", "").strip()
        edgar = None
        if contact and os.environ.get("NEWS_FEED_SEC", "1") != "0":
            from agents.sec import Edgar

            edgar = Edgar(contact)
        self.sec_on = edgar is not None
        polled = float("-inf")
        try:
            while True:
                loop = asyncio.get_running_loop().time()
                if edgar and loop - polled >= SEC_EVERY_S:
                    polled = loop
                    try:
                        await self.poll_sec(edgar)
                        self.sec_ok, self.sec_error = now_ny().isoformat(), None
                    except Exception as e:  # it must outlive anything a read can do
                        if self.sec_error is None:
                            log.warning(
                                "news feed: the SEC can't be read (%s: %s)", type(e).__name__, e
                            )
                        self.sec_error = f"{type(e).__name__}: {e}"[:200]
                try:
                    await self.score()
                except ModelUnavailableError:
                    pass  # said once by the model's loader; items keep tone None
                except Exception as e:
                    log.warning("news feed: not scored (%s: %s)", type(e).__name__, e)
                await asyncio.sleep(2.0)
        finally:
            if edgar:
                await edgar.aclose()

    def status(self) -> dict:
        return {"on": self.sec_on, "last_ok": self.sec_ok, "error": self.sec_error}


news_feed_service = NewsFeedService()
