#!/usr/bin/env python3
"""H-ORB5: does an opening-range breakout do better on the first five minutes, in stocks in play, than on fifteen?

Usage:  python orb_first_five.py FIRST_DAY LAST_DAY (--data DIR | --npz FILE) [--symbols A,B,..] [--bar T] [--ready]
        python orb_first_five.py --dry

Two long-only rules on 1-minute regular-session bars, each on its own account (minute 0 = 9:30 New York):
- CURRENT: range = minutes 0-14, 0.15%..3% wide. Signal: a close above its high x 1.0005 on volume >= 1.2 x the range's
  mean; buy at the next open. Stop at the middle of the range, to break-even at +1R, a trailing stop from +2R.
- NEW: range = minutes 0-4, same band, their volume >= its mean over the 14 sessions before, close of minute 4 above the
  open. Buy the first trade above the range's high. Stop 0.10 x ATR(14) under the fill; it never moves.
Both: $15 risk, $1,500 a position, 3 positions, one try a symbol and day, entries before 11:30, none once the day has
lost $40, out at 15:55 (12:55 on a half day). Each entry is decided on what was known at the end of the minute before.

Pass rule, NEW minus CURRENT at Tiered commissions over every day of the span: (1) net > 0, (2) in both halves,
(3) before costs, (4) without its best day, (5) with costs x1.5, (6) from at least half as many trades unless NEW's own
net is > 0, (7) without its best symbol. The t, Fixed commissions, the harsh entry minute and the years don't decide.
"""

import argparse
import math
import sys
from collections.abc import Callable, Iterator
from datetime import date, datetime, time, timedelta
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np

PAPER_LIST = "TSLA,META,QQQ,SPY,AVGO,NFLX,CRM,ADBE,IWM"
BP = 1e-4
HALF_SPREAD_BP = {"QQQ": 0.3, "SPY": 0.3, "AAPL": 0.4, "NVDA": 0.5, "IWM": 0.5, "MSFT": 0.7, "AMZN": 0.7, "GOOGL": 0.8,
                  "TSLA": 1.0, "META": 1.0, "AMD": 1.0}  # others 1.5
SELL_FEE = 20.6e-6
RISK, SIZE, SLOTS, DAY_LOSS = 15.0, 1500.0, 3, -40.0
BAND = (0.0015, 0.03)
LAST_ENTRY = 120  # an entry's minute is under it (11:30)
FULL, HALF = 390, 210
HISTORY, LOOKBACK = 14, 25  # sessions averaged, and how far back they may lie when some are missing
SPLIT = (0.55, 1.8)
OPEN, HIGH, LOW, CLOSE, VOLUME = range(5)
TRADES, GROSS, NET = range(3)


class Day(NamedTuple):
    """One symbol's day: the minutes that traded (0-14 always did) and what was known before the open."""

    minute: list[int]
    o: list[float]
    h: list[float]
    l: list[float]
    c: list[float]
    v: list[float]
    flat: int  # the minute everything is sold
    half: float  # half the spread, a fraction of the price
    volume5: float  # mean volume of minutes 0-4 over the sessions before
    atr: float


class Trade(NamedTuple):
    exit: int  # minute
    gross: float
    net: float


class Rule(NamedTuple):
    entries: Callable[[Day], Iterator[int]]  # positions in Day of the bars it would buy in
    trade: Callable[[Day, int, str], Trade | None]


# --- the two rules --------------------------------------------------------------------------------------------------


def commission(plan: str, shares: int, value: float) -> float:
    if plan == "fixed":
        return min(max(1.0, 0.005 * shares), 0.01 * value)
    return min(max(0.35, 0.0035 * shares), 0.01 * value) + 0.0032 * shares


def in_band(day: Day, n: int) -> bool:
    low = min(day.l[:n])
    return BAND[0] <= (max(day.h[:n]) - low) / low <= BAND[1]


def size(price: float, stop: float) -> int:
    return min(int(RISK / (price - stop)), int(SIZE / price)) if price > stop else 0


def ride(day: Day, k: int, stop: float, manage: Callable[[int, float], float]) -> tuple[int, float, bool]:
    """Holds from bar k on: (bar, mid price, at a stop?) of the sale. ``manage`` gives the stop after a bar's close."""
    for i in range(k, len(day.minute)):
        if day.minute[i] >= day.flat:
            return i, day.o[i], False
        if day.l[i] <= stop:
            return i, min(day.o[i], stop), True
        stop = manage(i, stop)
    return len(day.minute) - 1, day.c[-1], False


def settle(day: Day, plan: str, shares: int, bought: tuple[float, float], sold: tuple[int, float, bool]) -> Trade:
    """``bought`` = (mid, fill)."""
    i, mid, at_stop = sold
    price = mid * (1 - day.half - 2 * BP * at_stop)
    costs = sum(commission(plan, shares, shares * p) for p in (bought[1], price)) + SELL_FEE * shares * price
    return Trade(day.minute[i], shares * (mid - bought[0]), shares * (price - bought[1]) - costs)


def current_entries(day: Day) -> Iterator[int]:
    if in_band(day, 15):
        level, volume = max(day.h[:15]) * 1.0005, 1.2 * sum(day.v[:15]) / 15
        for k in range(16, len(day.minute)):
            if day.minute[k] >= LAST_ENTRY:
                return
            if day.c[k - 1] > level and day.v[k - 1] >= volume:
                yield k


def current_trade(day: Day, k: int, plan: str) -> Trade | None:
    fill = day.o[k] * (1 + day.half)
    first_stop = round((max(day.h[:15]) + min(day.l[:15])) / 2, 2)
    shares = size(fill * 1.001, first_stop)
    risk = fill - first_stop
    if shares < 1 or risk <= 0:
        return None
    width = min(max(risk / fill, 0.005), 0.02)
    fees = 2 * commission(plan, shares, shares * fill) + SELL_FEE * shares * fill
    even = math.ceil((fill + fees / shares + (day.half + 2 * BP) * fill) * 100 - 1e-9) / 100
    trailing = False

    def manage(i: int, stop: float) -> float:
        nonlocal trailing
        gain = day.c[i] - fill
        if trailing:
            return max(stop, day.h[i] * (1 - width))
        if gain >= 2 * risk:
            trailing = True
            return day.c[i] * (1 - width)
        return max(stop, even) if gain >= risk and day.c[i] > even else stop

    return settle(day, plan, shares, (day.o[k], fill), ride(day, k, first_stop, manage))


def new_entries(day: Day) -> Iterator[int]:
    if in_band(day, 5) and sum(day.v[:5]) >= day.volume5 and day.c[4] > day.o[0]:
        high = max(day.h[:5])
        first = next((k for k in range(5, len(day.minute)) if day.h[k] > high), None)
        if first is not None and day.minute[first] < LAST_ENTRY:
            yield first


def new_trade(day: Day, k: int, plan: str, harsh: bool = False) -> Trade | None:
    high = max(day.h[:5])
    mid = max(day.o[k], high)
    fill = mid * (1 + day.half + BP)
    stop = round(fill - 0.10 * day.atr, 2)
    shares = size(fill, stop)
    if shares < 1:
        return None
    seen = day.l[k] if harsh or day.o[k] > high else day.c[k]  # bought inside the bar: its low may have come before
    sold = (k, min(mid, stop), True) if seen <= stop else ride(day, k + 1, stop, lambda _, s: s)
    return settle(day, plan, shares, (mid, fill), sold)


CURRENT = Rule(current_entries, current_trade)
NEW = Rule(new_entries, new_trade)
HARSH = Rule(new_entries, partial(new_trade, harsh=True))


def lost_enough(trades: list[Trade], minute: int) -> bool:
    """Whether the closed trades' net had reached the day's limit at the end of any minute before this one."""
    ends = {t.exit for t in trades if t.exit < minute}
    return any(sum(t.net for t in trades if t.exit <= end) <= DAY_LOSS for end in ends)


def play_day(days: list[Day | None], rule: Rule, plan: str) -> dict[int, Trade]:
    """The day's trades by symbol position. A symbol's try is spent when it is sized, not when no slot is free."""
    chances = sorted((day.minute[k], s, k) for s, day in enumerate(days) if day for k in rule.entries(day))
    tried, taken = set(), {}
    for minute, s, k in chances:
        if s in tried or sum(t.exit >= minute for t in taken.values()) >= SLOTS:
            continue
        if lost_enough(list(taken.values()), minute):
            break
        tried.add(s)
        if trade := rule.trade(days[s], k, plan):
            taken[s] = trade
    return taken


def play(book: list[list[Day | None]], rule: Rule, plan: str) -> np.ndarray:
    """[day, symbol, (trades, gross, net)]"""
    out = np.zeros((len(book), len(book[0]), 3))
    for d, days in enumerate(book):
        for s, trade in play_day(days, rule, plan).items():
            out[d, s] = 1, trade.gross, trade.net
    return out


# --- the data -------------------------------------------------------------------------------------------------------


def find_backend(*near: str) -> Path | None:
    """The repo's backend/ above this script or above one of ``near``, put on the import path."""
    for start in (__file__, *near):
        for folder in Path(start).resolve().parents:
            if (folder / "backend" / "backtest" / "data.py").is_file():
                sys.path.insert(0, str(folder / "backend"))
                return folder / "backend"
    return None


def calendar_sessions(first: str, last: str) -> dict[str, int]:
    """Minutes of each trading day from LOOKBACK sessions before ``first``, {} if the repo's calendar lacks a year."""
    from app.core import market_calendar as cal

    day, end = date.fromisoformat(cal.sessions_before(date.fromisoformat(first), LOOKBACK)[0]), date.fromisoformat(last)
    if not set(range(day.year, end.year + 1)) <= {d.year for d in cal.HOLIDAYS}:
        return {}
    span = (day + timedelta(k) for k in range((end - day).days + 1))
    return {str(d): FULL if cal.rth_close(d) == cal.RTH_CLOSE else HALF for d in span if cal.is_trading_day(d)}


def load_store(root: str, symbols: list[str], lengths: dict[str, int]) -> np.ndarray:
    """[symbol, day, minute, field] from a backtest data folder, nan where there is no bar."""
    from backtest.data import NY, DataStore

    store = DataStore(root)
    bars = np.full((len(symbols), len(lengths), FULL, 5), np.nan)
    for s, symbol in enumerate(symbols):
        rows = np.array(store.bars(symbol), dtype=float).reshape(-1, 6)
        for n, (day, length) in enumerate(lengths.items()):
            opening = datetime.combine(date.fromisoformat(day), time(9, 30), NY).timestamp()
            a, b = np.searchsorted(rows[:, 0], (opening, opening + 60 * length))
            bars[s, n, ((rows[a:b, 0] - opening) // 60).astype(int)] = rows[a:b, 1:]
    return bars


def load_npz(path: str, wanted: list[str], known: dict[str, int], first: str, last: str):
    """(symbols, sessions, bars) of an .npz; without the repo's calendar its days and bar counts give the sessions."""
    with np.load(path) as z:
        syms, days, raw = [str(s) for s in z["syms"]], [str(d)[:10] for d in z["days"]], z["bars"]
        counts = np.broadcast_to(z["nb"], (len(syms), len(days))).max(axis=0)
    if unknown := set(wanted) - set(syms):
        sys.exit(f"not in {path}: {', '.join(sorted(unknown))}")
    symbols = wanted or syms
    if not known:
        start = max(0, sum(d < first for d in days) - LOOKBACK)
        known = {d: HALF if c <= HALF else FULL for d, c in list(zip(days, counts, strict=True))[start:] if d <= last}
    bars = np.full((len(symbols), len(known), FULL, 5), np.nan)
    at = {d: k for k, d in enumerate(days)}
    here = [(n, at[d]) for n, d in enumerate(known) if d in at]
    for s, symbol in enumerate(symbols):
        for n, k in here:
            bars[s, n] = np.round(raw[syms.index(symbol), k].astype(float), 4)  # float32 cents back to cents
    return symbols, known, bars


def present(bars: np.ndarray, lengths: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """([symbol, day, minute] that has a bar, [symbol, day] that is complete)."""
    inside = np.arange(FULL) < np.array(lengths)[:, None]
    there = np.isfinite(bars).all(axis=3) & (np.nan_to_num(bars[..., :VOLUME]) > 0).all(axis=3) & inside
    return there, (there.sum(axis=2) >= 0.98 * np.array(lengths)) & there[:, :, :15].all(axis=2)


def missing(symbols: list[str], days: list[str], complete: np.ndarray, first: str) -> list[str]:
    """What isn't there: symbol-days of the span, and sessions of history before it."""
    start, out = sum(d < first for d in days), []
    for s, symbol in enumerate(symbols):
        if gone := [d for n, d in enumerate(days) if n >= start and not complete[s, n]]:
            which = "every day" if len(gone) == len(days) - start else " ".join(gone)
            out.append(f"{symbol}: {len(gone)} of {len(days) - start} days without complete bars: {which}")
        if (before := int(complete[s, max(0, start - LOOKBACK):start].sum())) < HISTORY:
            out.append(f"{symbol}: {before} complete sessions before {first}, needs {HISTORY}")
    return out


def prepare(symbols: list[str], days: list[str], lengths: list[int], bars: np.ndarray, first: str):
    """(the span's days as [day][symbol] Day or None = left out, notes on who is left out and why)."""
    there, complete = present(bars, lengths)
    start = sum(d < first for d in days)
    book: list[list[Day | None]] = [[None] * len(symbols) for _ in days[start:]]
    notes = missing(symbols, days, complete, first)
    for s, symbol in enumerate(symbols):
        half = HALF_SPREAD_BP.get(symbol, 1.5) * BP
        seen: list[tuple[int, bool, float, float]] = []  # (day, split at its open, volume of 0-4, true range)
        close, short = None, 0
        for n in np.flatnonzero(complete[s]):
            minutes = np.flatnonzero(there[s, n])
            b = bars[s, n, minutes]
            split = close is not None and not SPLIT[0] <= b[0, OPEN] / close <= SPLIT[1]
            if split:
                notes.append(f"{symbol}: opened at x{b[0, OPEN] / close:.2f} of the close before on {days[n]}, taken"
                             f" for a split: left out that day and the next {HISTORY} sessions")
            past = [x for x in seen if n - x[0] <= LOOKBACK][-HISTORY:]
            short += n >= start and len(past) < HISTORY
            if n >= start and len(past) == HISTORY and not split and not any(x[1] for x in past):
                book[n - start][s] = Day(minutes.tolist(), *b.T.tolist(), lengths[n] - 5, half,
                                         sum(x[2] for x in past) / HISTORY, sum(x[3] for x in past) / HISTORY)
            high, low = b[:, HIGH].max(), b[:, LOW].min()
            true_range = high - low if close is None else max(high, close) - min(low, close)
            seen.append((n, split, b[:5, VOLUME].sum(), true_range))
            close = b[-1, CLOSE]
        if short:
            notes.append(f"{symbol}: out on {short} days, under {HISTORY} complete sessions in the {LOOKBACK} before")
    return book, notes


# --- the verdict ----------------------------------------------------------------------------------------------------


def total(result: np.ndarray, field: int = NET) -> np.ndarray:
    return result[..., field].sum(axis=1)


def t_of(x: np.ndarray) -> float:
    sd = x.std(ddof=1) if len(x) > 1 else 0.0
    return float(x.mean() / sd * math.sqrt(len(x))) if sd > 0 else 0.0


def judge(current: np.ndarray, new: np.ndarray) -> list[tuple[str, float, bool]]:
    """The seven checks at Tiered: (text, $ a day, OK?). Sums carry the sign; every day of the span counts."""
    n = len(new)
    net, gross = total(new) - total(current), total(new, GROSS) - total(current, GROSS)
    dearer = gross - 1.5 * (gross - net)
    by_symbol = (new - current)[..., NET].sum(axis=0)
    a, b = net[: n // 2], net[n // 2:]
    trades, base = new[..., TRADES].sum(), current[..., TRADES].sum()
    values = [
        ("1 net difference", net.sum() / n),
        ("2 the weaker half of the span", min(a.sum() / max(len(a), 1), b.sum() / len(b))),
        ("3 before costs", gross.sum() / n),
        ("4 without its best day", (net.sum() - net.max()) / max(n - 1, 1)),
        ("5 with costs x1.5", dearer.sum() / n),
        ("7 without its best symbol", (net.sum() - by_symbol.max()) / n),
    ]
    out = [(text, float(v), bool(v > 1e-9)) for text, v in values]
    enough = bool(trades >= base / 2 or total(new).sum() > 0)
    out.insert(5, (f"6 {trades:.0f} trades against {base:.0f}, or NEW's own net", float(total(new).sum() / n), enough))
    return out


def line(name: str, r: np.ndarray) -> str:
    trades = r[..., TRADES].sum()
    net, gross = (r[..., f].sum() / max(trades, 1) for f in (NET, GROSS))
    return (f"  {name:22} {trades:6.0f} trades | net ${total(r).mean():+8.3f} a day, ${net:+7.3f} a trade"
            f" | gross ${gross:+7.3f} a trade")


def report(book: list[list[Day | None]], days: list[str], bar: float | None) -> bool:
    cur, new = play(book, CURRENT, "tiered"), play(book, NEW, "tiered")
    cur_fixed, new_fixed, harsh = play(book, CURRENT, "fixed"), play(book, NEW, "fixed"), play(book, HARSH, "tiered")
    checks = judge(cur, new)
    diff = total(new) - total(cur)
    print("Tiered commissions")
    print(line("CURRENT", cur), line("NEW", new), sep="\n")
    print("NEW minus CURRENT, $ a day")
    for text, value, ok in checks:
        print(f"  {text:46} {value:+8.3f}  {'OK' if ok else 'FAILS'}")
    print("Beside it, not deciding")
    beside = f" (bar {bar:.2f})" if bar is not None else ""
    print(f"  t of the difference over {len(days)} days {t_of(diff):+.2f}{beside}")
    print(f"  NEW's own net ${total(new).mean():+.3f} a day, t {t_of(total(new)):+.2f}")
    print(line("CURRENT, Fixed", cur_fixed), line("NEW, Fixed", new_fixed), sep="\n")
    print(f"  difference at Fixed ${(total(new_fixed) - total(cur_fixed)).mean():+.3f} a day")
    print(line("NEW, harsh entry bar", harsh))
    print(f"  difference with the harsh entry bar ${(total(harsh) - total(cur)).mean():+.3f} a day")
    years = np.array([d[:4] for d in days])
    for year in np.unique(years):
        y = years == year
        print(f"  {year} ({y.sum():3} days): difference ${diff[y].mean():+8.3f}, NEW ${total(new)[y].mean():+8.3f},"
              f" CURRENT ${total(cur)[y].mean():+8.3f} a day")
    passed = all(ok for *_, ok in checks)
    print(f"MAKES MONEY {'YES' if total(new).sum() > 0 else 'NO'}")
    print(f"VERDICT {'PASS' if passed else 'FAIL'}")
    return passed


# --- made-up days with known answers --------------------------------------------------------------------------------

RANGE15 = (0, 390, (100, 100.4, 99.6, 100, 1000))  # high 100.4, middle 100.00
SIGNAL = [RANGE15, (20, 21, (100, 100.6, 100, 100.6, 1200)), (21, 390, (100.6, 100.6, 100.6, 100.6, 1000))]
RANGE5 = [(0, 390, (100, 100.4, 99.8, 100.2, 1000)), (8, 390, (100.8, 100.8, 100.8, 100.8, 1000))]  # high 100.4


def painted(parts: list[tuple], length: int = FULL) -> np.ndarray:
    """[minute, field]: (from, to, bar) one over the other."""
    bars = np.full((FULL, 5), np.nan)
    for a, b, bar in parts:
        bars[a:min(b, length)] = bar
    return bars


def made(parts: list[tuple], length: int = FULL) -> Day:
    """Half spread 1 bp, 5,000 shares in a usual first five minutes, ATR $5."""
    return Day(list(range(length)), *painted(parts)[:length].T.tolist(), length - 5, BP, 5000.0, 5.0)


def one(rule: Rule, parts: list[tuple], plan: str = "tiered", length: int = FULL) -> tuple[float, ...]:
    """(exit minute, gross, net) of the day's only trade, () without one."""
    return tuple(play_day([made(parts, length)], rule, plan).get(0, ()))


def known_answers() -> list[str]:
    """Every answer below is worked out by hand from the rules; returns those the code gets wrong."""
    wrong: list[str] = []

    def expect(name: str, got, want) -> None:
        a, b = np.array(got, dtype=float).ravel(), np.array(want, dtype=float).ravel()
        if a.shape != b.shape or not np.allclose(a, b, rtol=0, atol=1e-4):
            wrong.append(f"{name}: {got}, by hand {want}")

    expect("Tiered: minimum, per share, 1%", [commission("tiered", *x) for x in ((100, 1e4), (1000, 5e3), (10, 20))],
           [0.67, 6.70, 0.232])
    expect("Fixed: minimum, per share, 1%", [commission("fixed", *x) for x in ((100, 1e4), (1000, 5e3), (10, 20))],
           [1, 5, 0.2])

    # CURRENT: buys 14 at 100.6 x 1.0001 = 100.61006 in minute 21; stop 100.00, R 0.61006; two Tiered orders 0.7896
    expect("held to 15:55", one(CURRENT, SIGNAL), (385, 0, 14 * (100.58994 - 100.61006) - 0.7896 - 0.02901))
    expect("held to 15:55, Fixed", one(CURRENT, SIGNAL, "fixed"), (385, 0, 14 * (100.58994 - 100.61006) - 2 - 0.02901))
    expect("held to 12:55", one(CURRENT, SIGNAL, length=HALF),
           (205, 0, 14 * (100.58994 - 100.61006) - 0.7896 - 0.02901))
    stopped = [*SIGNAL, (30, 31, (100.3, 100.3, 99.9, 100, 1000))]
    expect("stop hit", one(CURRENT, stopped), (30, -8.4, 14 * (99.97 - 100.61006) - 0.7896 - 0.02883))
    expect("one try", one(CURRENT, [*stopped, (50, 51, (100.6, 101, 100.6, 101, 1200))])[:1], [30])
    gap = [*SIGNAL, (30, 31, (99.5, 99.6, 99.4, 99.5, 1000))]
    expect("gap through the stop", one(CURRENT, gap), (30, -15.4, 14 * (99.47015 - 100.61006) - 0.7896 - 0.02869))
    dip = (30, 31, (101, 101, 100.5, 101, 1000))
    even = [*SIGNAL, (25, 30, (101.2, 101.3, 101.1, 101.25, 1000)), dip]  # +0.64: to 100.6987, up to 100.70
    expect("break-even", one(CURRENT, even), (30, 1.4, 14 * (100.66979 - 100.61006) - 0.7896 - 0.02903))
    expect("break-even, Fixed: 100.79", one(CURRENT, even, "fixed"),
           (30, 2.66, 14 * (100.759763 - 100.61006) - 2 - 0.02906))
    short_of_it = [*SIGNAL, (25, 30, (101.2, 101.3, 101.1, 101.21, 1000)), (30, 390, (100.5,) * 4 + (1000,))]
    expect("+0.98R moves nothing", one(CURRENT, short_of_it),
           (385, -1.4, 14 * (100.48995 - 100.61006) - 0.7896 - 0.02898))
    w = 0.61006 / 100.61006
    trail = [*SIGNAL, (25, 26, (101, 102, 101, 102, 1000)), (26, 27, (102, 103, 101.5, 102.9, 1000)),
             (27, 28, (103, 103, 102, 102.5, 1000))]
    expect("trail from +2R, raised after the bar", one(CURRENT, trail),
           (27, 14 * (103 * (1 - w) - 100.6), 14 * (103 * (1 - w) * 0.9997 - 100.61006) - 0.7896 - 0.02952))
    late = [RANGE15, (118, 119, (100, 100.6, 100, 100.6, 1200)), (119, 390, (100.6, 100.6, 100.6, 100.6, 1000))]
    expect("bought at 11:29", one(CURRENT, late)[:1], [385])
    expect("not at 11:30", one(CURRENT, [RANGE15, (119, 120, (100, 100.6, 100, 100.6, 1200))]), ())
    expect("too little volume", one(CURRENT, [RANGE15, (20, 21, (100, 100.6, 100, 100.6, 1199))]), ())
    expect("under the high x 1.0005", one(CURRENT, [RANGE15, (20, 21, (100, 100.6, 100, 100.45, 1200))]), ())
    dear = [(a, b, tuple(16 * x for x in bar[:4]) + bar[4:]) for a, b, bar in SIGNAL]
    cheap_later = [*dear, (50, 390, (1400, 1400, 1400, 1400, 1000)), (60, 61, (1400, 1610, 1400, 1610, 1200))]
    expect("0 shares spend the try", one(CURRENT, cheap_later), ())

    # NEW: buys 14 at 100.4 x 1.0002 = 100.42008 inside minute 7; stop 99.92
    inside = [*RANGE5[:1], (5, 7, (100.2, 100.4, 100, 100.2, 1000)), RANGE5[1]]
    entry = [*inside, (7, 8, (100.2, 100.9, 100.1, 100.8, 1000))]
    expect("bought at the range high", one(NEW, entry), (385, 5.6, 14 * (100.78992 - 100.42008) - 0.7896 - 0.02907))
    dipped = [*inside, (7, 8, (100.2, 100.9, 99.9, 100.8, 1000))]
    expect("low before or after? held", one(NEW, dipped)[:1], [385])
    out = 14 * (99.92 * 0.9997 - 100.42008) - 0.7896 - 0.02881
    expect("harsh: out", one(HARSH, dipped), (7, -6.72, out))
    expect("closed under the stop", one(NEW, [*inside, (7, 8, (100.2, 100.9, 99.8, 99.85, 1000))]), (7, -6.72, out))
    opened = [*inside, (7, 8, (100.6, 100.9, 100.1, 100.8, 1000))]  # fill 100.62012, stop 100.12
    expect("opened above it: the low counts", one(NEW, opened),
           (7, -6.72, 14 * (100.12 * 0.9997 - 100.62012) - 0.7896 - 0.02887))
    expect("gap through NEW's stop", one(NEW, [*entry, (9, 10, (99, 99.1, 98.9, 99, 1000))]),
           (9, -19.6, 14 * (98.9703 - 100.42008) - 0.7896 - 0.02854))
    expect("quiet first five minutes", one(NEW, [*entry, (0, 1, (100, 100.4, 99.8, 100.2, 999))]), ())
    expect("first five minutes down", one(NEW, [*entry, (4, 5, (100, 100.4, 99.8, 100, 1000))]), ())
    expect("range over 3%", one(NEW, [*entry, (2, 3, (100, 100.4, 97.4, 100, 1000))]), ())
    expect("range under 0.15%", one(NEW, [*entry, (0, 5, (100, 100.14, 100, 100.1, 1000))]), ())

    # the account: 3 slots in symbol order, and the day's loss limit
    def who(rule: Rule, *days: list[tuple]) -> list[int]:
        return sorted(play_day([made(d) for d in days], rule, "tiered"))

    expect("3 positions, NEW's fourth is gone", who(NEW, entry, entry, entry, entry), [0, 1, 2])
    again = [*SIGNAL, (31, 32, (100.6, 100.7, 100.6, 100.6, 1200))]
    expect("3 positions, CURRENT's fourth waits", who(CURRENT, stopped, SIGNAL, SIGNAL, again), [0, 1, 2, 3])
    same = [*SIGNAL, (29, 30, (100.6, 100.7, 100.6, 100.6, 1200))]  # would buy in the minute of the stop
    expect("a slot is free only the minute after", who(CURRENT, stopped, SIGNAL, SIGNAL, same), [0, 1, 2])
    later = [RANGE15, (40, 41, (100, 100.6, 100, 100.6, 1200)), (41, 390, (100.6, 100.6, 100.6, 100.6, 1000))]
    crash = [*SIGNAL, (30, 31, (95, 95, 95, 95, 1000))]  # 14 x -5.6: past the limit
    expect("no entry after -$40", who(CURRENT, crash, later), [0])
    expect("entry after -$9.78", who(CURRENT, stopped, later), [0, 1])
    rich = [*SIGNAL, (35, 36, (110, 110, 110, 110, 1000)), (36, 37, (109, 109, 105, 105, 1000))]  # +$100 by minute 36
    expect("the limit holds after a gain", who(CURRENT, crash, rich, later), [0, 1])

    # history, missing bars and splits: 40 quiet sessions, range 1.00, first five minutes 5,000 shares
    days = [str(date(2024, 1, 1) + timedelta(k)) for k in range(40)]
    quiet = [(0, 390, (100, 100.5, 99.5, 100, 1000))]
    bars = np.stack([painted(quiet)] * 40)[None].repeat(3, axis=0)
    bars[0, 24, 50] = 100, 103.5, 99.5, 100, 1000  # one true range of 4
    bars[1, 30:, :, :VOLUME] *= 0.5  # 2 for 1
    bars[2, 28, 300:] = np.nan  # no afternoon
    bars[0, 26, 380:387] = np.nan  # over 15:55, still 98%
    bars[0, 26, 20:, :VOLUME] = 100.6
    bars[0, 26, 387, :VOLUME] = 101
    bars[0, 26, 20, VOLUME] = 1200
    book, notes = prepare(["TSLA", "META", "IWM"], days, [FULL] * 40, bars, days[25])
    expect("ATR and volume of 14 sessions", (book[0][0].atr, book[0][0].volume5), ((13 + 4) / 14, 5000))
    expect("ATR with a jump of the close before", book[14][0].atr, (12 + 1.5 + 1.1) / 14)
    expect("left out at a split", [d for d in range(15) if book[d][1] is None], range(5, 15))
    expect("a missing symbol-day", [d for d in range(15) if book[d][2] is None], [3])
    expect("both said once", [sum(s in n for n in notes) for s in ("TSLA", "META", "IWM")], [0, 1, 1])
    expect("15:55 is missing: the next open", play(book, CURRENT, "tiered")[1, 0, :2], [1, 14 * 0.4])

    # the checks: 4 days, 2 symbols, a cost of $1 a trade
    flat = np.zeros((4, 2, 3))
    better = np.array([[[1, 3, 2], [1, 2, 1]]] * 4, dtype=float)
    expect("all checks hold", [ok for *_, ok in judge(flat, better)], [1] * 7)
    expect("their values", [v for _, v, _ in judge(flat, better)], [3, 3, 5, 3, 2, 3, 1])
    luck = better.copy()
    luck[1:, :, NET] = -1  # one good day: 3, then -2 a day
    expect("a lucky day, a bad half, costs", [ok for *_, ok in judge(flat, luck)], [0, 0, 1, 0, 0, 1, 0])
    fewer = np.array([[[1, -2, -3], [1, -2, -3]]] * 4, dtype=float), np.zeros((4, 2, 3))
    fewer[1][0, 0] = 1, -1, -2
    expect("hardly trades", [ok for *_, ok in judge(*fewer)], [1, 1, 1, 1, 1, 0, 1])
    single = better.copy()
    single[:, 1, NET] = -1.5
    expect("one symbol only", [ok for *_, ok in judge(flat, single)][-1:], [0])
    return wrong


# --- made-up markets ------------------------------------------------------------------------------------------------


def market(rng: np.random.Generator, symbols: int, days: int, planted: bool) -> np.ndarray:
    """Martingale prices, busy at the open and the close; a minute is six steps, with the exact high and low between.

    Planted: three days in ten trade 2.5 x the volume, and there the price gains 2% in the half hour after it first
    leaves the range of minutes 0-4 upwards."""
    m, steps = np.arange(FULL), 6
    shape = 1 + 2.5 * np.exp(-m / 20) + 0.8 * np.exp((m - FULL) / 25)
    daily = rng.uniform(0.012, 0.035, (symbols, 1, 1, 1))
    sd = daily * (shape / np.sqrt((shape**2).sum() * steps))[:, None]
    move = sd * rng.standard_normal((symbols, days, FULL, steps)) - sd**2 / 2
    move[:, :, 0, 0] += 0.5 * daily[..., 0, 0] * rng.standard_normal((symbols, days))  # overnight
    end = move.reshape(symbols, -1).cumsum(axis=1).reshape(move.shape)
    begin = end - move
    begin[:, :, 0, 0] = end[:, :, 0, 0]
    up, down = (np.sqrt((end - begin) ** 2 - 2 * sd**2 * np.log(1 - rng.random(move.shape))) for _ in range(2))
    high, low = ((begin + end + up) / 2).max(axis=3), ((begin + end - down) / 2).min(axis=3)
    logs = np.stack([begin[..., 0], high, low, end[..., -1]], axis=-1)
    noise = 0.35 * rng.standard_normal((symbols, days, 1)) + 0.5 * rng.standard_normal((symbols, days, FULL))
    volume = shape * np.exp(noise)
    if planted:
        hot = rng.random((symbols, days)) < 0.3
        volume[hot] *= 2.5
        beyond = high > high[:, :, :5].max(axis=2, keepdims=True)
        since = m - np.where(beyond.any(axis=2), beyond.argmax(axis=2), FULL)[..., None]
        logs += (0.02 * np.clip(since / 30, 0, 1) * hot[..., None])[..., None]
    prices = np.round(rng.uniform(60, 500, (symbols, 1, 1, 1)) * np.exp(logs), 2)
    return np.concatenate([prices, np.round(1e4 * volume)[..., None]], axis=-1)


def made_up(rng: np.random.Generator, planted: bool, span: int = 120) -> tuple[list[list[Day | None]], list[str]]:
    symbols = PAPER_LIST.split(",")
    days = [str(date(2024, 1, 1) + timedelta(k)) for k in range(LOOKBACK + span)]
    bars = market(rng, len(symbols), len(days), planted)
    return prepare(symbols, days, [FULL] * len(days), bars, days[LOOKBACK])[0], days[LOOKBACK:]


def dry() -> int:
    wrong = known_answers()
    print("known answers:", "all right" if not wrong else "\n  ".join(["WRONG", *wrong]))
    rng = np.random.default_rng(5)
    results = []
    for _ in range(20):
        book, _ = made_up(rng, planted=False)
        results.append([play(book, rule, "tiered") for rule in (CURRENT, NEW, HARSH)])
    current, new, harsh = (np.concatenate(r) for r in zip(*results, strict=True))
    passes = sum(all(ok for *_, ok in judge(c, n)) for c, n, _ in results)
    losing = bool(total(new).sum() < 0)
    print("20 markets with nothing in them, 120 days each:")
    print(line("CURRENT", current), line("NEW", new), line("NEW, harsh entry bar", harsh), sep="\n")
    losers = sum(total(n).sum() < 0 for _, n, _ in results)
    print(f"  NEW loses money: {'yes' if losing else 'NO'} ({losers} of 20 markets)")
    print(f"  the checks pass by luck on {passes} of 20")
    print("a trend planted after first-five-minute breaks on heavy volume:")
    book, days = made_up(rng, planted=True)
    passed = report(book, days, None)
    found = passed and total(play(book, NEW, "tiered")).sum() > 0
    good = not wrong and losing and found
    print("dry:", "OK" if good else "NOT OK")
    return 0 if good else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="H-ORB5: first-five-minute breakout against the running 15-minute one")
    ap.add_argument("first", nargs="?", help="YYYY-MM-DD")
    ap.add_argument("last", nargs="?", help="YYYY-MM-DD")
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--data", help="a backtest data folder")
    source.add_argument("--npz", help="bars[symbol, day, minute, field], days, nb, syms")
    ap.add_argument("--symbols", default="", help="A,B,.. in order of priority")
    ap.add_argument("--bar", type=float, help="the t to print beside the result")
    ap.add_argument("--ready", action="store_true", help="only check that the data is complete")
    ap.add_argument("--dry", action="store_true", help="made-up days and markets")
    a = ap.parse_args()
    if a.dry:
        return dry()
    if not (a.first and a.last and (a.data or a.npz)):
        ap.error("needs FIRST_DAY LAST_DAY and --data or --npz")
    first, last = str(date.fromisoformat(a.first)), str(date.fromisoformat(a.last))
    symbols = [s for s in a.symbols.upper().split(",") if s]
    sessions = calendar_sessions(first, last) if find_backend(a.data or a.npz) else {}
    if a.npz and not sessions:
        print("no calendar for these days: a day that isn't in the file goes unnoticed")
    if a.npz:
        symbols, sessions, bars = load_npz(a.npz, symbols, sessions, first, last)
    elif sessions:
        symbols = symbols or PAPER_LIST.split(",")
        bars = load_store(a.data, symbols, sessions)
    else:
        sys.exit("--data needs the repo's backend/ above this script or the folder, and days its calendar knows")
    days, lengths = list(sessions), list(sessions.values())
    span = [d for d in days if d >= first]
    if not span:
        sys.exit(f"no trading day from {first} to {last}")
    print(f"H-ORB5, {span[0]} to {span[-1]}: {len(span)} days, {', '.join(symbols)}")
    if a.ready:
        gone = missing(symbols, days, present(bars, lengths)[1], first)
        print("\n".join(gone) or "ready: every symbol has complete bars on every day")
        return 1 if gone else 0
    book, notes = prepare(symbols, days, lengths, bars, first)
    if not any(map(any, book)):
        sys.exit("\n".join([*notes, "no symbol-day can be judged"]))
    print("\n".join(["Left out for both rules:", *notes] if notes else ["Nothing left out"]))
    report(book, span, a.bar)
    return 0


if __name__ == "__main__":
    sys.exit(main())
