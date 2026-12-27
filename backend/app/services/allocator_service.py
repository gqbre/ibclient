"""The allocator's data and settings (the rules: ``app/core/allocator.py``).

All of it is kept in ``backtest/data/allocator`` (backed up like the recordings):

  * ``settings.json``: as last changed on the dashboard; no file = the defaults.
  * ``changes.jsonl``: every change of them, when, by whom and why, with the old and the new values.
  * ``<day>.json``: the sizes given to the algos: what was decided, and what a day's result must be
    divided by before the next risk weights are taken from it, else a smaller size would read as a
    calmer algo.
"""

import json
import logging
import os
from datetime import date, timedelta
from pathlib import Path

from backtest import DATA_DIR, scorecard

from app.core import allocator as rules
from app.core.errors import AppError, NotFoundError
from app.core.market_calendar import is_trading_day, now_ny, sessions_before
from app.services.algo_service import ALGOS as REGISTRY
from app.services.market_service import market_service

log = logging.getLogger(__name__)
TITLES = {str(a["key"]): a["title"] for a in REGISTRY}


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(data, indent=1))
    part.replace(path)


class AllocatorService:
    def __init__(self) -> None:
        self.folder = Path(DATA_DIR) / "allocator"
        self.executions = os.path.join(DATA_DIR, "executions")
        self._state: tuple[date, dict] | None = None
        self._results: tuple[tuple, dict] | None = None

    # --- settings ---

    def settings(self) -> rules.Settings:
        """As saved; the defaults when there are none. A broken file is logged and changes nothing."""
        try:
            return rules.Settings.model_validate_json((self.folder / "settings.json").read_text())
        except FileNotFoundError:
            return rules.Settings()
        except (OSError, ValueError) as e:
            log.error("allocator settings can't be read, the defaults apply: %s", e)
            return rules.Settings()

    def save(self, settings: rules.Settings, by: str, why: str = "") -> None:
        """``by``: who changed them (the request's tag, or the program that did)."""
        old, new = self.settings().model_dump(), settings.model_dump()
        changed = {k: [old[k], new[k]] for k in new if old[k] != new[k]}
        if not changed:
            return
        _write(self.folder / "settings.json", new)
        at = now_ny().isoformat(timespec="seconds")
        log.info("allocator settings changed by %s: %s", by, changed)
        with (self.folder / "changes.jsonl").open("a") as f:
            f.write(json.dumps({"at": at, "by": by, "why": why, "changed": changed}) + "\n")

    def last_change(self) -> dict | None:
        try:
            return json.loads((self.folder / "changes.jsonl").read_text().splitlines()[-1])
        except OSError, ValueError, IndexError:
            return None

    # --- what it goes by ---

    @staticmethod
    def day() -> date:
        """Today, or the next trading day while there is none."""
        day = now_ny().date()
        while not is_trading_day(day):
            day += timedelta(days=1)
        return day

    async def market(self) -> dict:
        """{state, vix, ratio}: the market before the day's open; read once a day, state None = unknown."""
        day = self.day()
        if self._state and self._state[0] == day:
            return self._state[1]
        closes: list[dict[str, float]] = []
        for index in ("VIX", "VIX3M"):
            try:
                bars = await market_service.get_history(
                    index, "1 day", "1 M", use_rth=True, index="CBOE"
                )
            except AppError as e:
                log.warning("allocator: %s can't be read (%s)", index, e)
                bars = []
            closes.append({str(b["date"])[:10]: float(b["close"]) for b in bars if b.get("close")})
        vix, vix3m = closes
        days = sessions_before(day, rules.RATIO_DAYS)
        found = {
            "state": rules.classify(vix, vix3m, days),
            "vix": vix.get(days[-1]),
            "vix3m": vix3m.get(days[-1]),
        }
        if found["state"] and found["vix3m"]:
            self._state = (day, found)  # complete: it can't change during the day
        return found

    def _given(self, day: str) -> dict:
        try:
            return json.loads((self.folder / f"{day}.json").read_text())["sizes"]
        except OSError, ValueError, KeyError:
            return {}

    def results(self) -> dict[str, list[float]]:
        """Each algo's dollars by session, at its usual size, from its first trade to the end of last
        month: the weights change once a month."""
        month = str(self.day().replace(day=1))
        days = [
            d
            for d in scorecard.saved_days(self.executions, "9999-12-31")
            if d < month and is_trading_day(date.fromisoformat(d))
        ]
        if self._results and self._results[0] == tuple(days):
            return self._results[1]
        net = {
            r["day"]: {a["algo"]: a["net"] for a in r["algos"]}
            for r in scorecard.calendar(self.executions)
        }
        out: dict[str, list[float]] = {}
        for key in rules.ALGOS:
            rows = [net[d].get(key, 0.0) / (self._given(d).get(key) or 1.0) for d in days]
            first = next((i for i, d in enumerate(days) if key in net[d]), len(days))
            out[key] = rows[first:]
        self._results = (tuple(days), out)
        return out

    # --- answers ---

    async def size(self, key: str) -> dict:
        """For an algo about to buy; recorded the first time it asks on a day."""
        if key not in rules.ALGOS:
            raise NotFoundError(f"The allocator doesn't size {key}")
        settings, market = self.settings(), await self.market()
        weights = rules.risk_weights(self.results()) if settings.by_risk else {}
        size = rules.size(key, settings, market["state"], weights)
        why = []
        if settings.by_state and key in rules.BY_STATE:
            why.append(f"market {market['state'] or 'state unknown'}")
        if settings.by_risk:
            why.append(f"risk x {weights[key]:.2f}" if key in weights else "risk: too few sessions")
        self._record(key, size, market)
        return {"size": size, "why": ", ".join(why) or "the usual size"}

    def _record(self, key: str, size: float, market: dict) -> None:
        day = str(self.day())
        given = self._given(day)
        if given.get(key) == size:
            return
        try:
            _write(self.folder / f"{day}.json", {"market": market, "sizes": given | {key: size}})
        except OSError as e:
            log.error("allocator: the day's sizes can't be saved (%s)", e)

    async def overview(self) -> dict:
        """For the dashboard: the settings, the market, and each algo's size with its parts, the risk
        part also while it is off."""
        settings, market = self.settings(), await self.market()
        results = self.results()
        ready = rules.risk_weights(results)
        sessions = min(rules.RISK_DAYS, max(map(len, results.values()), default=0))
        soon = ready or (
            rules.risk_weights(results, sessions) if sessions >= rules.PREVIEW_DAYS else {}
        )
        both = settings.model_copy(update={"by_state": True, "by_risk": True})
        return {
            "day": str(self.day()),
            "settings": settings.model_dump()
            | {
                "bounds": {
                    k: (settings.bounds.get(k) or rules.Bounds()).model_dump() for k in rules.ALGOS
                }
            },
            "market": market,
            "risk_days": rules.RISK_DAYS,
            "last_change": self.last_change(),
            "algos": [
                {
                    "key": k,
                    "title": TITLES[k],
                    "state_size": settings.state_sizes[market["state"]]
                    if k in rules.BY_STATE and market["state"]
                    else None,
                    "risk_size": round(soon[k], 2) if k in soon else None,
                    "sessions": len(results[k]),
                    "risk_ready": k in ready,
                    "size": rules.size(k, settings, market["state"], ready),
                    "with_both": rules.size(k, both, market["state"], soon),
                }
                for k in rules.ALGOS
            ],
        }


allocator_service = AllocatorService()
