"""How nervous the market is before today's open, and a purchase size that follows it.

Two parts, each usable alone:

  * ``classify`` / ``read_state``: the state (CALM, NORMAL, STRESSED, CRISIS) from CBOE closes before
    today. It knows nothing of any algo.
  * ``SizeByState``: one algo's sizes in those states, asked right before a purchase:

        self.size = SizeByState(self.backend, os.environ.get("MY_STATE_SIZES", "0.5,1,1.5,1.5"), log)
        dollars = NOTIONAL * await self.size.today()

Nothing is saved: a restart reads the same closes. Which sizes an algo gets is a matter of evidence:
for the rebound algos see backend/algo/README.md ("Size by the market's state").
"""

from collections.abc import Callable, Mapping
from datetime import date

from utils.client import BackendClient
from utils.market_hours import now_ny, sessions_before

STATES = ("CALM", "NORMAL", "STRESSED", "CRISIS")
RATIO_DAYS = 3  # sessions VIX / VIX3M is averaged over
MOST = 1.5  # times the usual size


def classify(vix: Mapping[str, float], vix3m: Mapping[str, float], days: list[str]) -> str | None:
    """The state after ``days`` (the last RATIO_DAYS sessions) from closes by day. None without the last
    day's VIX. VIX over VIX3M means fear of the next weeks above that of the next months; without it VIX
    decides alone, and CALM, which needs both, is NORMAL."""
    if days[-1] not in vix:
        return None
    fear, ratio = vix[days[-1]], None
    if all(d in vix and vix3m.get(d) for d in days):
        ratio = sum(vix[d] / vix3m[d] for d in days) / len(days)
    inverted = ratio is not None and ratio >= 1.0
    if fear >= 35 or (fear >= 25 and inverted):
        return "CRISIS"
    if fear >= 25 or inverted:
        return "STRESSED"
    return "CALM" if fear < 15 and ratio is not None and ratio < 0.9 else "NORMAL"


async def read_state(backend: BackendClient, today: date) -> str | None:
    """The state before ``today``'s open; None when yesterday's VIX can't be read."""
    closes = []
    for index in ("VIX", "VIX3M"):
        bars = await backend.history(index, "1 day", "1 M", use_rth=True, index="CBOE")
        closes.append({str(b["date"])[:10]: float(b["close"]) for b in bars if b.get("close")})
    return classify(closes[0], closes[1], sessions_before(today, RATIO_DAYS))


class SizeByState:
    """What to multiply an algo's usual purchase by today. Purchases only: no sale may depend on it."""

    def __init__(self, backend: BackendClient, sizes: str, log: Callable[[str], None]) -> None:
        """``sizes``: one number for each of STATES, "1,1,1,1" = always the usual size."""
        values = [float(x) for x in sizes.split(",")]
        if len(values) != len(STATES) or not all(0 <= v <= MOST for v in values):
            raise ValueError(f"needs {len(STATES)} sizes from 0 to {MOST:g}: {sizes!r}")
        self.sizes = dict(zip(STATES, values, strict=True))
        self._backend, self._log = backend, log
        self._today: tuple[date | None, float] = (None, 1.0)

    def __str__(self) -> str:
        return "size " + ", ".join(f"{s.lower()} x {v:g}" for s, v in self.sizes.items())

    async def today(self) -> float:
        """Read once a day, at the first call, so all of a day's purchases have one size. The usual
        size when VIX can't be read."""
        day = now_ny().date()
        if self._today[0] != day:
            size = 1.0
            if set(self.sizes.values()) != {1.0}:
                state = await read_state(self._backend, day)
                size = self.sizes[state] if state else 1.0
                self._log(f"market {state or 'state unknown (no VIX)'}: size x {size:g}")
            self._today = (day, size)
        return self._today[1]
