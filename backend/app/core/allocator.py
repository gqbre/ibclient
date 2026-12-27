"""How much each algo may trade today: a number its usual size is multiplied by.

The algos decide what to trade, this decides how much. Two parts, each with its own switch on the
dashboard, both off until the owner turns one on; until then every algo trades its usual size:

  * **the market's state**: the rebound algos (``BY_STATE``) buy less when the market is calm and more
    when it is stressed, by VIX and VIX3M before the open (Nagel, RFS 2012: buying what others must sell
    pays more then). Tested on 2009-26; the same failed for vwap, orb, gap and pairs.
  * **risk**: once a month, less for the algos whose results swing most. Tested on the same trades:
    a steadier total. More for those that did well lately was tested beside it and lost.

The two are multiplied, kept within the algo's own bounds and under one ceiling. Only purchases ask; no
exit or stop depends on it. Pure: ``services/allocator_service`` reads the data and keeps the settings.
"""

from collections.abc import Mapping
from statistics import pstdev

from pydantic import BaseModel, Field, model_validator

STATES = ("CALM", "NORMAL", "STRESSED", "CRISIS")
RATIO_DAYS = 3  # sessions VIX / VIX3M is averaged over
RISK_DAYS = 126  # sessions of results a risk weight needs, as tested
PREVIEW_DAYS = 20  # from here on the dashboard shows what it would be
BY_STATE = frozenset({"rsi_pullback", "low_close_rebound"})
# The algos that ask for their size. Another one joins here and with two lines of its own.
ALGOS = (
    "low_close_rebound",
    "rsi_pullback",
    "vwap_reversion",
    "orb",
    "gap_continuation",
    "pairs_stat_arb",
)


class Bounds(BaseModel):
    least: float = Field(default=0.5, ge=0, le=2)
    most: float = Field(default=1.5, ge=0, le=2)

    @model_validator(mode="after")
    def _ordered(self):
        if self.least > self.most:
            raise ValueError("the smallest size is above the largest")
        return self


class Settings(BaseModel):
    model_config = {"extra": "forbid"}

    by_state: bool = False
    by_risk: bool = False
    ceiling: float = Field(
        default=1.5, ge=0, le=2, description="No algo trades more than this times its size"
    )
    state_sizes: dict[str, float] = Field(
        default_factory=lambda: {"CALM": 0.5, "NORMAL": 1.0, "STRESSED": 1.5, "CRISIS": 1.5}
    )
    bounds: dict[str, Bounds] = Field(
        default_factory=dict, description="By algo; default 0.5 to 1.5"
    )

    @model_validator(mode="after")
    def _known(self):
        if set(self.state_sizes) != set(STATES) or not all(
            0 <= v <= 2 for v in self.state_sizes.values()
        ):
            raise ValueError(
                f"state_sizes needs a size from 0 to 2 for each of {', '.join(STATES)}"
            )
        if unknown := set(self.bounds) - set(ALGOS):
            raise ValueError(f"no such algo here: {', '.join(sorted(unknown))}")
        return self


def classify(vix: Mapping[str, float], vix3m: Mapping[str, float], days: list[str]) -> str | None:
    """The market's state after ``days`` (the last RATIO_DAYS sessions) from closes by day. None without
    the last day's VIX. VIX over VIX3M means fear of the next weeks above that of the next months; without
    it VIX decides alone, and CALM, which needs both, is NORMAL."""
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


def risk_weights(results: Mapping[str, list[float]], need: int = RISK_DAYS) -> dict[str, float]:
    """Each algo's weight from its last ``need`` sessions' dollars at its usual size (0 for a day without a
    trade): one over their standard deviation, 0.5 to 1.5 times the mean, then the mean set to 1. Only
    algos with that many sessions; {} with fewer than two of them, or for one that never moved."""
    swing = {k: pstdev(v[-need:]) for k, v in results.items() if len(v) >= need}
    raw = {k: 1 / s for k, s in swing.items() if s > 0}
    if len(raw) < 2:
        return {}
    mean = sum(raw.values()) / len(raw)
    kept = {k: min(1.5, max(0.5, v / mean)) for k, v in raw.items()}
    mean = sum(kept.values()) / len(kept)
    return {k: v / mean for k, v in kept.items()}


def size(key: str, settings: Settings, state: str | None, weights: Mapping[str, float]) -> float:
    """What ``key`` multiplies its usual size by. What isn't known, or is switched off, counts as 1."""
    out = 1.0
    if settings.by_state and key in BY_STATE and state:
        out *= settings.state_sizes[state]
    if settings.by_risk:
        out *= weights.get(key, 1.0)
    b = settings.bounds.get(key) or Bounds()
    return round(min(settings.ceiling, b.most, max(b.least, out)), 2)
