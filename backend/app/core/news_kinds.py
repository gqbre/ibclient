"""What kind of news a headline is, and how much such news usually moves a stock. Pure.

The importance comes from 742 stocks, July to December 2026, move on the day against the stock's normal day, market
taken out: earnings and guidance 2.7x (``high``), management changes 1.8x and share sales 1.5x (``medium``), every
other kind 1.0x to 1.3x (``low``). It says how far a stock tends to move, not which way, and not that the move is still
there to trade: after a gap of 2% or more on news before the open, earnings and guidance went on the same way only
about half the time. By keywords, so some headlines land in the wrong kind.
"""

import re

HIGH, MEDIUM, LOW = "high", "medium", "low"
RATING = "analyst rating or price target"

# A headline about an event to come, a round-up, or about the price itself is not news of the event.
_NOT_NEWS = re.compile(
    r"preview|to report|to announce|will report|will release|expects to report|ahead of|what to (watch|expect)"
    r"|conference call|to host|announces (date|timing)|heard on the street|market talk|stock(s)? (to watch|on the move)"
    r"|roundup|barron"
    r"|\b(shares?|stock)\b.*\b(up|down|rise|rises|fall|falls|surge|surges|jump|jumps|drop|drops|plunge|plunges|soar"
    r"|soars|slide|slides|sink|sinks|gain|gains|climb|climbs|higher|lower|rall)"
    r"|\b(trading halt|premarket|after[- ]hours movers)\b",
    re.I,
)
_RATING = re.compile(
    r"price target|\brating (is )?(maintained|reiterated)|\b(upgraded|downgraded)\b|initiat\w+ coverage"
    r"|\b(upgrades?|downgrades?)\b.*\b(to|at) (strong )?(buy|sell|hold|neutral|outperform|underperform"
    r"|overweight|underweight|equal)",
    re.I,
)
# The first that matches wins.
_KINDS = [
    (kind, importance, re.compile(pattern, re.I))
    for kind, importance, pattern in (
        (
            "takeover or merger",
            LOW,
            r"\b(to acquire|to be acquired|acquisition of|takeover|buyout|merger|merge with|tender offer"
            r"|to buy .* (for|in) \$|go(ing)? private|explor\w+ (a )?sale|strategic alternatives)",
        ),
        (
            "drug trial or FDA decision",
            LOW,
            r"\b(fda|phase [123i]+|topline|top-line|clinical trial|trial (results|data)|pdufa"
            r"|complete response letter|breakthrough therapy)",
        ),
        (
            "guidance",
            HIGH,
            r"\b(raises?|lifts?|boosts?|cuts?|lowers?|slashes|withdraws?|reaffirms?)\b.*\b(guidance|outlook|forecast)"
            r"|\b(guidance|outlook|forecast)\b.*\b(raised|cut|lowered|above|below)"
            r"|\bpreliminary .*(results|revenue)|\bwarns\b.*\b(revenue|sales|profit|earnings|margins?|demand|shortfall)\b",
        ),
        (
            "earnings",
            HIGH,
            r"\b(reports?|announces?|posts?)\b.*\b(results|earnings)\b"
            r"|\b([1-4]q|q[1-4])\b.*\b(eps|profit|loss|revenue|results|beat|miss)"
            r"|\bearnings (beat|miss)|\b(beats|misses)\b.*\b(estimates|consensus|expectations)",
        ),
        ("short-seller report", LOW, r"\bshort[- ](seller|report)|hindenburg|muddy waters|citron"),
        (
            "investigation or lawsuit",
            LOW,
            r"\b(investigat\w+|probe|subpoena|lawsuit|sues|sued|antitrust|recall|data breach|cyber\w*|indict\w+"
            r"|settlement|restat\w+)\b",
        ),
        (
            "share sale",
            MEDIUM,
            r"\b(public offering|secondary offering|stock offering|share offering|convertible (senior )?notes"
            r"|at-the-market|prices .* offering|private placement)",
        ),
        (
            "management change",
            MEDIUM,
            r"\b(ceo|cfo|chief executive|chief financial)\b.*"
            r"\b(resign\w*|step\w* down|retir\w+|depart\w*|replac\w+|appoint\w*|names?|oust\w+|fired)"
            r"|\b(names|appoints)\b.*\b(ceo|cfo|chief executive|chief financial)",
        ),
        (
            "contract or partnership",
            LOW,
            r"\b(contract|partnership|partners? with|collaboration|supply (deal|agreement)|agreement with|awarded"
            r"|order from|deal with)\b",
        ),
        (
            "added to an index",
            LOW,
            r"\b(join|joins|added to|to replace|inclusion in)\b.*\b(s&p|nasdaq[- ]100|index)",
        ),
        ("buyback, dividend or split", LOW, r"\b(buyback|repurchase|dividend|stock split)\b"),
        ("product launch", LOW, r"\b(launch\w*|unveil\w*|introduc\w+)\b"),
    )
]
# A filing's title is the company and what its 8-K items say (agents/sec.py ITEMS).
_FILED = (
    ("financial results", "earnings", HIGH),
    ("earlier results that can't be relied on", "earnings", HIGH),
    ("a change of directors or officers", "management change", MEDIUM),
    ("an acquisition or sale completed", "takeover or merger", LOW),
    ("a change of control", "takeover or merger", LOW),
    ("a cybersecurity incident", "investigation or lawsuit", LOW),
)


def classify(source: str, title: str) -> tuple[str | None, str | None]:
    """(kind, importance), or (None, None) when it is none of the known kinds."""
    if source.startswith("SEC"):
        said = title.rpartition(": ")[2]
        return next(((k, i) for words, k, i in _FILED if words in said), (None, None))
    if _NOT_NEWS.search(title):
        return None, None
    if source == "BRFUPDN" or _RATING.search(
        title
    ):  # BRFUPDN: Briefing.com's upgrades and downgrades
        return RATING, LOW
    return next(((k, i) for k, i, pattern in _KINDS if pattern.search(title)), (None, None))
