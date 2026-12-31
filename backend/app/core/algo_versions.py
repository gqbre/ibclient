"""Each algo's versions: the first trading day (New York) each set of trading rules ran, and what it was.

A new version means the entry, exit, size or choice of stocks changed; a fix or a log line doesn't.
Add the line in the change that alters the rules. A trade belongs to the version running on the day it
was entered, and an algo is judged on its current version's trades only. The order tag stays
``algo:<key>``: the algos find their own orders by it.
"""

VERSIONS: dict[str, list[tuple[str, str]]] = {
    "top_trade_rate": [
        ("2026-11-24", "order-book entries, long and short"),
        ("2026-11-27", "break-even stops cover all costs"),
        ("2026-11-30", "a short still under break-even is closed after 10 min"),
        ("2026-12-02", "depth lines follow each scan's best-ranked names"),
        ("2026-12-09", "a short's stop becomes a trail at the all-cost line"),
        ("2026-12-14", "no shorts under the short sale restriction"),
        ("2026-12-16", "X5 exit ladder"),
        ("2026-12-28", "buys only"),
        ("2026-12-31", "pullback to VWAP on good companies, stop and trail"),
    ],
    "orb": [
        ("2026-11-24", "opening-range breakout"),
        ("2026-11-27", "break-even stops cover all costs"),
        ("2026-12-28", "nine symbols"),
    ],
    "vwap_reversion": [
        ("2026-11-24", "buys dips below VWAP"),
        ("2026-12-28", "breakout with VWAP, long and short"),
    ],
    "gap_continuation": [
        ("2026-11-24", "largest gaps, long and short"),
        ("2026-12-15", "exit in the closing auction"),
        ("2026-12-16", "no leveraged or inverse ETFs"),
        ("2026-12-28", "shorts only, stop 3 ATR"),
    ],
    "news_sentiment": [
        ("2026-11-24", "headline score, trailing stop"),
        ("2026-12-29", "buys 15 min after a headline naming the company"),
        ("2026-12-30", "holds results winners three days"),
    ],
    "soxl_soxs": [
        ("2026-11-24", "EMA / momentum switch between SOXL and SOXS"),
        ("2026-11-27", "disaster stop at IB"),
        ("2026-12-07", "the switch ignores the night session"),
        ("2026-12-28", "SOXL overnight after a falling day"),
    ],
    "order_flow_imbalance": [
        ("2026-11-24", "Level 2 scalper"),
        ("2026-12-07", "a frozen book is skipped"),
        ("2026-12-28", "turn-day rule on SOXX"),
    ],
    "pairs_stat_arb": [
        ("2026-11-24", "two ETF pairs"),
        ("2026-11-30", "plus stocks against their sector ETF"),
        ("2026-12-29", "no ETF pairs; stocks open only with VIX 20 or more"),
    ],
    "rsi_pullback": [("2026-11-24", "six ETFs"), ("2026-12-28", "34 ETFs, at most 10 held")],
    "etf_dual_momentum": [
        ("2026-11-24", "12-month score, 0.5% margin"),
        ("2026-11-27", "2 / 6 / 12-month score, 1% margin"),
    ],
    "low_close_rebound": [("2026-12-28", "the night after a low close")],
    "month_end_treasury": [("2026-12-22", "month-end Treasury drift")],
    "option_regime": [
        ("2026-11-24", "any strategy the regime suggests"),
        ("2026-12-01", "spreads narrowed along the listed strikes"),
        ("2026-12-29", "bull call spreads only"),
    ],
}


def current(algo: str) -> tuple[int, str, str]:
    """(number, since, what) of the version running now; (1, "", "") for an algo with no history."""
    history = VERSIONS.get(algo)
    return (len(history), *history[-1]) if history else (1, "", "")
