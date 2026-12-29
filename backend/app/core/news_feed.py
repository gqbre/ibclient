"""The one stream of new company news, from every source, in the order it reached us.

An item is {seq, symbol, time (the source's stamp), arrived (when this backend got it), source, id, title, same_as
(the seq of an earlier item of the symbol telling the same story), kind and importance (``core/news_kinds.py``), tone (FinBERT, None until scored or for a filing)}.
Kept in memory (the last KEEP) and appended to ``backtest/data/news_feed/<day>.jsonl`` as it arrives, so sources can
be compared later: who had a story first.
"""

import json
import logging
import re
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

from app.core import clock
from app.core.market_calendar import NY, now_ny
from app.core.news_kinds import classify

log = logging.getLogger(__name__)

DIR = Path(__file__).resolve().parents[2] / "backtest" / "data" / "news_feed"
KEEP = 5000
SAME_STORY = 0.8  # share of words two titles of one symbol have in common (Jaccard)
SAME_STORY_WITHIN = timedelta(hours=24)
_PART = re.compile(r"(\s+a)?\s+-\d-$")  # Dow Jones: a long release comes in parts, "... a -2-"


def word_set(headline: str) -> frozenset[str]:
    """Lower-cased words of a headline, numbers dropped (rewrites change them)."""
    return frozenset(w for w in re.findall(r"[a-z][a-z']*", headline.lower()))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0


class NewsFeed:
    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.items: deque[dict] = deque(maxlen=KEEP)
        self.seq = 0
        self._seen: set[tuple[str, str, str]] = set()  # (symbol, source, id)

    def restore(self, days: int = 2) -> int:
        """Reload the last ``days`` recorded files, so a restart forgets nothing and the numbering goes on."""
        loaded = 0
        for path in sorted(DIR.glob("*.jsonl"))[-days:] if DIR.is_dir() else []:
            for line in path.read_text().splitlines():
                try:
                    item = json.loads(line)
                    key = (item["symbol"], item["source"], item["id"])
                except ValueError, KeyError:  # a line cut off by a crash
                    continue
                if key not in self._seen:
                    self._seen.add(key)
                    self.items.append(item)
                    self.seq = max(self.seq, item["seq"])
                    loaded += 1
        return loaded

    def add(
        self, symbol: str, source: str, item_id: str, title: str, time: datetime, **more
    ) -> dict | None:
        """The new item, or None when this source already gave it for this symbol."""
        key = (symbol, source, item_id)
        if key in self._seen:
            return None
        self._seen.add(key)
        arrived = now_ny()
        words = word_set(_PART.sub("", title))
        same = next(
            (
                i["seq"]
                for i in self.items
                if i["symbol"] == symbol
                and i["same_as"] is None
                and time - datetime.fromisoformat(i["time"]) < SAME_STORY_WITHIN
                and jaccard(words, word_set(_PART.sub("", i["title"]))) >= SAME_STORY
            ),
            None,
        )
        self.seq += 1
        kind, importance = classify(source, title)
        item = {
            "kind": kind,
            "importance": importance,
            "seq": self.seq,
            "symbol": symbol,
            "time": time.astimezone(NY).isoformat(),
            "arrived": arrived.isoformat(),
            "source": source,
            "id": item_id,
            "title": title,
            "same_as": same,
            "tone": None,
            **more,
        }
        self.items.append(item)
        self._record(item)
        return item

    def since(self, seq: int = 0, symbols: set[str] | None = None, limit: int = 200) -> list[dict]:
        """Items after ``seq``, oldest first; the newest ``limit`` when there are more."""
        found = [
            i for i in self.items if i["seq"] > seq and (not symbols or i["symbol"] in symbols)
        ]
        return found[-limit:]

    def _record(self, item: dict) -> None:
        try:
            DIR.mkdir(parents=True, exist_ok=True)
            day = datetime.fromtimestamp(clock.time(), NY).date()
            with open(DIR / f"{day}.jsonl", "a") as f:
                f.write(json.dumps(item) + "\n")
        except OSError as e:
            log.warning("news feed not recorded: %s", e)


feed = NewsFeed()
