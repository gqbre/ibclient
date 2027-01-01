"""Daily long/short trend on eight futures markets: the rule, the markets and the book it holds.

Each market's forecast (-1 .. 1) is its move over 63, 126 and 252 sessions in units of its own
daily volatility; ``futures_sim`` turns it into whole contracts. Tested once on full-size CME
history 2011-2026 (USD 170k): +0.44% a year after costs, t 0.60 against the 2.13 it needed: FAIL.
``algo/futures_trend_algo.py`` follows it forward without placing orders.
"""

from __future__ import annotations

from statistics import stdev

from backtest.daily.futures_sim import Result, Sizing, Traded, simulate

CAPITAL = 170_000.0
IDM = 1.5  # scales positions up for the diversification between markets
HORIZONS = (63, 126, 252)
# The micro contracts: dollars per point, and one tick in dollars (slippage a side). 10Y is quoted
# in yield, so the same rule on its own series is long the yield when the note's rule is short.
MARKETS = [
    Traded("MES", 5.0, 1.25),
    Traded("M2K", 5.0, 0.5),
    Traded("10Y", 1000.0, 1.0),
    Traded("MGC", 10.0, 1.0),
    Traded("SIL", 1000.0, 5.0),
    Traded("MCL", 100.0, 1.0),
    Traded("M6E", 12500.0, 1.25),
    Traded("M6A", 10000.0, 1.0),
]


def forecast(closes: list[float]) -> float:
    """-1 (short) .. 1 (long) from back-adjusted closes (price points, so only differences count)."""
    sigma = stdev(b - a for a, b in zip(closes[-61:], closes[-60:], strict=False))
    total = 0.0
    for n in HORIZONS:
        if len(closes) > n:
            z = (closes[-1] - closes[-1 - n]) / (sigma * n**0.5)
            total += max(-2.0, min(2.0, z)) / 2
    return total / len(HORIZONS)


def book(
    series: dict[str, list[dict]],
    bars: dict[str, dict[str, dict[str, dict]]],
    capital: float = CAPITAL,
) -> Result:
    """The rule run over every day given: its daily P&L, what it holds and what it would trade."""
    markets = [m for m in MARKETS if series.get(m.root)]
    sizing = Sizing(capital=capital, n=len(MARKETS), idm=IDM)
    return simulate(markets, series, bars, forecast, sizing)
