"""A daily futures portfolio in whole contracts, sized by volatility; the rule is the caller's.

``simulate`` takes, per market, the stitched series (``futures_data.stitch``) and the contracts' own
bars, and a ``forecast(adjusted closes so far) -> -1 .. 1``. Each day:

- a decision made on the previous session's close fills at this bar's open, costing ``fee`` +
  ``slip`` per contract; a roll closes the old contract and opens the new one at their opens (two
  trades);
- the position is marked on the held contract's own prices (never the adjusted ones);
- then, on this close: contracts = forecast x capital x vol_target x idm /
  (n x multiplier x daily point volatility x sqrt(252)); the whole book is scaled down when its
  expected volatility (the last ``cov_days`` days' covariance) passes ``vol_cap``; a position
  changes only when that number is ``buffer`` or more contracts from what is held.

Signals see the back-adjusted closes in price points (only differences of them mean anything: a
later roll shifts the whole history by a constant).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Traded:
    """A market as traded: dollars per point of the series, dollars of slippage a contract a side."""

    root: str
    multiplier: float
    slip: float


@dataclass(frozen=True)
class Sizing:
    capital: float
    n: int  # markets sharing the risk
    vol_target: float = 0.10
    idm: float = 1.0
    vol_cap: float = 0.15
    buffer: float = 0.75
    fee: float = 1.0  # dollars a contract a side
    warmup: int = 252
    vol_days: int = 60
    cov_days: int = 252


@dataclass
class Result:
    days: list[str] = field(default_factory=list)
    pnl: list[float] = field(default_factory=list)  # dollars after costs, per day
    costs: float = 0.0
    trades: int = 0  # contracts traded, rolls included
    by_market: dict[str, float] = field(default_factory=dict)
    held: dict[str, int] = field(default_factory=dict)  # days with a position
    positions: dict[str, int] = field(default_factory=dict)  # contracts after the last day
    pending: dict[str, int] = field(default_factory=dict)  # targets for each market's next open


def simulate(
    markets: list[Traded],
    series: dict[str, list[dict]],
    bars: dict[str, dict[str, dict[str, dict]]],
    forecast: Callable[[list[float]], float],
    sizing: Sizing,
    cost_scale: float = 1.0,
) -> Result:
    rows = {m.root: {r["date"]: r for r in series[m.root]} for m in markets}
    days = sorted({d for m in markets for d in rows[m.root]})
    index = {m.root: i for i, m in enumerate(markets)}
    changes = np.zeros((len(days), len(markets)))  # daily point changes, 0 = no session
    closes: dict[str, list[float]] = {m.root: [] for m in markets}
    qty = {m.root: 0 for m in markets}
    pending: dict[str, int] = {}
    contract: dict[str, str] = {}
    last: dict[str, float] = {}  # the held contract's last close
    out = Result(by_market={m.root: 0.0 for m in markets}, held={m.root: 0 for m in markets})
    started = False
    for t, day in enumerate(days):
        total = 0.0
        today = [m for m in markets if day in rows[m.root]]
        for m in today:
            row, q = rows[m.root][day], qty[m.root]
            new = pending.pop(m.root, q)
            per_side = (sizing.fee + m.slip) * cost_scale
            points, traded = 0.0, abs(new - q)
            old = contract.get(m.root)
            if old is not None and old != row["contract"]:  # the roll
                bar = bars[m.root].get(old, {}).get(day)
                points += q * ((bar["open"] if bar else last[m.root]) - last[m.root])
                traded = abs(q) + abs(new)
            elif old is not None:
                points += q * (row["open"] - last[m.root])
            points += new * (row["close"] - row["open"])
            cost = traded * per_side
            pnl = points * m.multiplier - cost
            total += pnl
            out.by_market[m.root] += pnl
            out.costs += cost
            out.trades += traded
            out.held[m.root] += new != 0
            qty[m.root], contract[m.root], last[m.root] = new, row["contract"], row["close"]
            history = closes[m.root]
            if history:
                changes[t, index[m.root]] = row["adj_close"] - history[-1]
            history.append(row["adj_close"])
        # decide on this close
        raw: dict[str, float] = {}
        for m in today:
            history = closes[m.root]
            if len(history) < sizing.warmup:
                continue
            sigma = float(np.std(np.diff(history[-sizing.vol_days - 1 :]), ddof=1))
            if sigma <= 0:
                continue
            raw[m.root] = (
                forecast(history)
                * sizing.capital
                * sizing.vol_target
                * sizing.idm
                / (sizing.n * m.multiplier * sigma * math.sqrt(252))
            )
        if started:
            out.days.append(day)
            out.pnl.append(total)
        if not raw:
            continue
        started = True
        book = np.array([raw.get(m.root, qty[m.root]) * m.multiplier for m in markets])
        window = changes[max(0, t - sizing.cov_days + 1) : t + 1]
        if len(window) > 1:
            cov = np.atleast_2d(np.cov(window, rowvar=False))
            vol = math.sqrt(max(0.0, float(book @ cov @ book)) * 252)
            if vol > sizing.vol_cap * sizing.capital:
                raw = {k: v * sizing.vol_cap * sizing.capital / vol for k, v in raw.items()}
        for root, want in raw.items():
            if abs(want - qty[root]) >= sizing.buffer:
                pending[root] = round(want)
    out.positions, out.pending = dict(qty), dict(pending)
    return out


def newey_west_t(values: list[float], lags: int = 5) -> float:
    """t of the mean with Bartlett-weighted autocovariances up to ``lags``."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n <= lags + 1:
        return 0.0
    e = x - x.mean()
    var = float(e @ e) / n
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * float(e[k:] @ e[:-k]) / n
    return float(x.mean() / math.sqrt(var / n)) if var > 0 else 0.0
