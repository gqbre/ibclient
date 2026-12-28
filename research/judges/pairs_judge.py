#!/usr/bin/env python3
"""H-PAIRS2: is there a better rule for pairs_stat_arb, for its ETF pairs (book A) or its residual book of stocks
against their sector ETF (book B)?

Written 2026-12-28, before any result was computed on the prices it reads. A change to a running algo, so the owner's
relative rule applies (research/README.md), with one condition on top: today's version loses in its earlier long tests
(R09; al1), and trading nothing would beat a loser, so a candidate must also make money.

DATA   Daily bars adjusted for dividends and splits, <DATA>/1day/SYMBOL.csv (the DataStore layout; an optional column
       `raw_close` = the price really traded, used for share counts, fees and spreads). VIX.csv for the state rule.
       Read as plain CSV: made on 2026-12-28 from Yahoo's daily chart data (its close, its adjusted close, its split events).
DAYS   tune 2007-01-01..2016-12-31, judge 2017-01-01..the last bar. The judge years were read before for the shipped
       rules (al1 to 2025-10; R09), never for these candidates' rules, though the allocator's test had sized this algo by
       VIX's state on them ("no better than chance"), so A4 and B4 aren't fully fresh. Signals may look back before the first day.
TRADES Decided on the day's close and filled at it (the algo decides 15:50-15:57 on live quotes; `--delay` fills one
       session later as a check). Whole shares, the shipped dollars: $1,000 a leg in A, $2,000 a stock in B.
COSTS  Every order: IBKR's Tiered commission (decides) or Fixed (what paper is billed, reported), the SEC fee on sales,
       half a spread = max(1 bp, half a cent a share), and borrow of 0.5% a year on every short dollar.
BOOK A (shipped: XLK:VUG, EWA:EWC; 90-day OLS beta of log prices, enter 2 <= |z| < 3.5, equal dollars, out at |z| <= 0.5,
       |z| >= 3.5, -$60 or 15 days)
  A1 slow            250-day window (200 at least), out at z crossing 0 or after 60 days, no z-stop, no dollar stop
  A2 recent winners  POOL at the shipped rules, but on the first session of each quarter only the (at most) 4 pairs whose
                     own net result over the last 504 sessions was highest and above 0 may open
  A3 slow, pool      A1's rule on POOL
  A4 pool, stressed  the shipped rules on POOL, opening only when VIX closed at 20 or more the day before
BOOK B (shipped: 61 stocks, 60 returns, |s| > 1.5, out at s > -0.5 / s < 0.75 or an unusable fit, hedges re-sized past 5%)
  B1 patient         out when s crosses 0 or after 20 sessions; an unusable fit is no reason to close; hedges past 20%
  B2 no news         no entry when one of the last 5 daily residuals is over 3 sd of the window's (a jump that size is
                     usually news, which doesn't revert: Da, Liu, Schaumburg 2014)
  B3 intraday moves  the score fitted on open-to-close returns only (pressure during the day reverts, overnight news
                     doesn't: Lou, Polk, Skouras 2019)
  B4 stressed only   entries only when VIX closed at 20 or more the day before (Nagel 2012)
  B5 patient, no news  B1 + B2
  B6 stock vs stock  every 5th session, in each sector: long the stock with the lowest 5-day residual / sd, short the
                     highest, equal dollars, no ETF
PICK   per book, the candidate with the highest t of its daily net on tune (Tiered) that nets > 0 and more than the shipped
       rule there. None: that book FAILS at tune and no candidate of it reads the judge years.
PASS   on the judge years, all of: net > 0 and more than the shipped book (Tiered); net > 0 with costs x 1.5; net > 0
       without its best day, without its best year and without its best pair / stock (B: a stock's own leg plus its share
       of the hedge); at least 60 trades. The t over days is printed beside the bar for N = the 5 variants known to
       have been read on these prices before (3 entry levels in al1, R09, the allocator's by-state test: a lower bound,
       the logs are local) + these 10, not decisive for a change (owner's rule 12-11), but no edge may be claimed under it.
       A B pass on these 61 names isn't final: they were chosen in 2026 (survivors), so it needs the point-in-time S&P 500.
Judge once: `--judge` runs the picks and the shipped books.
After the tune run and before the judge run, two reviewers (one repeated the four books with its own code) found two cost
errors, both fixed then, no rule changed: `raw_close` still carried later splits (BKNG 25 times too cheap in 2007, so too
many shares and fees), and borrow was charged on each stock's share of a sector hedge instead of on the netted short. The
picks stayed A1 and B4.
The judge ran twice. The first run (commit 9e5dc25) printed `nan` for the shipped book B: the new borrow line divided 0 by
0 when a stock's hedge share was exactly $0, and B4 "failed" against that nan. Only that division was changed; every
number that wasn't nan is the same in both runs.

Usage (from the repo root): python research/judges/pairs_judge.py DATA --tune | --judge [--fixed] [--delay] [--trades FILE]
"""

import argparse
import csv
import math
import os
import sys
from collections import defaultdict
from datetime import date

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiplicity import t_bar

TUNE = ("2007-01-01", "2016-12-31")
JUDGE = ("2017-01-01", "2099-12-31")
PRIOR_VARIANTS = 5
SHIPPED_PAIRS = ["XLK:VUG", "EWA:EWC"]
POOL = [
    *SHIPPED_PAIRS,
    "EWU:EWQ", "EWN:EWD", "EWP:EWI", "EWH:EWS", "EWY:EWT", "EWZ:EWW", "KBE:KRE", "XHB:ITB", "XOP:OIH", "IBB:XBI",
    "EEM:VWO", "VNQ:IYR", "GDX:GLD", "SLV:GLD",
]  # fmt: skip
UNIVERSE = {
    "XLF": "BAC WFC C GS MS AXP USB PNC SCHW",
    "XLE": "CVX COP SLB EOG OXY HAL VLO APA DVN",
    "XLV": "JNJ MRK ABT AMGN GILD BMY MDT",
    "XLY": "LOW MCD NKE SBUX TGT F EBAY BKNG",
    "XLP": "PG KO PEP MO CL KMB GIS SYY",
    "XLU": "DUK SO NEE D AEP EXC SRE XEL ED PEG",
    "XLB": "LIN DD NEM FCX NUE APD ECL IP VMC MLM",
}
STOCK_ETF = {s: e for e, names in UNIVERSE.items() for s in names.split()}
LEG_A, LEG_B = 1000.0, 2000.0
WINDOW = 60
KAPPA_MIN = 252 / 30
SEC_FEE = 20.6e-6
BORROW = 0.005 / 252


class Prices:
    """Closes, opens and raw closes on SPDR trading days, as arrays with NaN where a symbol has no bar."""

    def __init__(self, folder: str, symbols: list[str]) -> None:
        rows = {}
        for sym in symbols:
            with open(os.path.join(folder, "1day", f"{sym}.csv"), newline="") as f:
                rows[sym] = {r["date"][:10]: r for r in csv.DictReader(f)}
        self.days = sorted(rows["XLF"])
        self.close, self.open, self.raw, self.last = {}, {}, {}, {}
        for sym, by_day in rows.items():
            got = [by_day.get(d) for d in self.days]
            self.close[sym] = np.array([float(r["close"]) if r else math.nan for r in got])
            seen = np.where(np.isnan(self.close[sym]), 0, np.arange(len(got)))
            self.last[sym] = self.close[sym][np.maximum.accumulate(seen)]  # the last close known, to mark by
            self.open[sym] = np.array([float(r["open"]) if r else math.nan for r in got])
            self.raw[sym] = np.array([float(r.get("raw_close") or r["close"]) if r else math.nan for r in got])

    def span(self, first: str, last: str) -> range:
        inside = [i for i, d in enumerate(self.days) if first <= d <= last]
        return range(inside[0], inside[-1] + 1)


class Ledger:
    """Positions in dollars, marked by adjusted returns; every order pays its costs. ``group`` books a result by pair or
    stock."""

    def __init__(self, px: Prices, plan: str, cost_x: float) -> None:
        self.px, self.plan, self.cost_x = px, plan, cost_x
        self.pos: dict[tuple[str, str], float] = {}  # (group, symbol) -> dollars, signed
        self.net = defaultdict(lambda: defaultdict(float))  # day index -> group -> $
        self.costs = 0.0
        self.gross = 0.0
        self.traded = 0.0
        self.orders = 0

    def commission(self, shares: float, price: float) -> float:
        cap = 0.01 * shares * price
        if self.plan == "fixed":
            return min(max(1.0, 0.005 * shares), cap)
        return min(max(0.35, 0.0035 * shares), cap) + 0.0032 * shares

    def mark(self, i: int) -> None:
        """Yesterday's positions earn today's return; shorts pay a day's borrow."""
        net, size = defaultdict(float), defaultdict(float)  # per symbol: groups' hedges offset
        for (_, sym), dollars in self.pos.items():
            net[sym] += dollars
            size[sym] += abs(dollars)
        for key, dollars in list(self.pos.items()):
            group, sym = key
            a, b = self.px.last[sym][i - 1], self.px.last[sym][i]
            if not (a > 0 and b > 0):
                continue
            pnl = dollars * (b / a - 1)
            share = abs(dollars) / size[sym] if size[sym] else 0.0
            borrow = BORROW * max(0.0, -net[sym]) * share * self.cost_x
            self.gross += pnl
            self.costs += borrow
            self.net[i][group] += pnl - borrow
            self.pos[key] = dollars + pnl

    def order(self, i: int, sym: str, dollars: float, split: dict[str, float]) -> None:
        """One order of ``dollars`` (signed); ``split``: group -> signed dollars of it (they add up to it)."""
        price = self.px.raw[sym][i]
        shares = abs(dollars) / price
        if shares <= 0:
            return
        half = max(1e-4, 0.005 / price)
        cost = self.commission(shares, price) + half * abs(dollars) + (SEC_FEE * -dollars if dollars < 0 else 0.0)
        cost *= self.cost_x
        self.costs += cost
        self.traded += abs(dollars)
        self.orders += 1
        size = sum(abs(x) for x in split.values())
        for group, x in split.items():
            self.net[i][group] -= cost * abs(x) / size
            key = (group, sym)
            left = self.pos.get(key, 0.0) + x
            if abs(left) < 0.01:
                self.pos.pop(key, None)
            else:
                self.pos[key] = left

    def trade(self, i: int, group: str, sym: str, dollars: float) -> None:
        self.order(i, sym, dollars, {group: dollars})


def whole(dollars: float, price: float) -> float:
    return dollars // price * price


# --- book A: ETF pairs ---


def zscore(px: Prices, a: str, b: str, i: int, window: int, least: int) -> float | None:
    x, y = np.log(px.close[b][max(0, i - window + 1) : i + 1]), np.log(px.close[a][max(0, i - window + 1) : i + 1])
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if len(x) < least or np.isnan(px.close[a][i]) or np.isnan(px.close[b][i]):
        return None
    vx = ((x - x.mean()) ** 2).sum()
    if vx <= 0:
        return None
    spread = y - ((x - x.mean()) * (y - y.mean())).sum() / vx * x
    sd = spread.std()
    return float((spread[-1] - spread.mean()) / sd) if sd > 0 else None


def run_pair(px, vix, spec, days, plan, cost_x, slow=False, stressed=False, allowed=None, delay=0):
    """One pair on its own ledger. ``allowed``: day index -> may it open. Returns (ledger, trades)."""
    a, b = spec.split(":")
    led, trades = Ledger(px, plan, cost_x), []
    window, least = (250, 200) if slow else (90, 60)
    held = None  # side of A, day opened, cost basis
    todo = None
    for i in days:
        led.mark(i)
        if todo and todo[0] == i:  # --delay: yesterday's decision
            act, side = todo[1], todo[2]
            todo = None
        else:
            z = zscore(px, a, b, i, window, least)
            act = side = None
            if held:
                side0, opened, entry_net = held
                unreal = sum(v for (g, _), v in led.pos.items() if g == spec) - entry_net
                age = (date.fromisoformat(px.days[i]) - date.fromisoformat(px.days[opened])).days
                if slow:
                    out = (z is not None and z * side0 >= 0) or age >= 60
                else:
                    out = (z is not None and (abs(z) <= 0.5 or abs(z) >= 3.5)) or age >= 15 or unreal <= -60.0
                if out:
                    act = "close"
            elif (
                z is not None
                and 2.0 <= abs(z) < 3.5
                and (not stressed or vix[i - 1] >= 20)
                and (allowed is None or allowed(spec, i))
            ):
                act, side = "open", -1 if z > 0 else 1
            if act and delay:
                todo = (i + 1, act, side)
                continue
        if act == "close" and held:
            for (_, sym), v in list(led.pos.items()):
                led.trade(i, spec, sym, -v)
            trades.append((px.days[held[1]], px.days[i], spec, held[0]))
            held = None
        elif act == "open" and not held:
            da, db = whole(LEG_A, px.raw[a][i]), whole(LEG_A, px.raw[b][i])
            if da > 0 and db > 0:
                led.trade(i, spec, a, side * da)
                led.trade(i, spec, b, -side * db)
                held = (side, i, side * (da - db))
    return led, trades


def add(ledgers: list[Ledger]) -> Ledger:
    out = Ledger(ledgers[0].px, ledgers[0].plan, ledgers[0].cost_x)
    for led in ledgers:
        for i, by in led.net.items():
            for g, v in by.items():
                out.net[i][g] += v
        out.costs, out.gross = out.costs + led.costs, out.gross + led.gross
        out.traded, out.orders = out.traded + led.traded, out.orders + led.orders
    return out


def book_a(px, vix, days, plan, cost_x, name="shipped", delay=0):
    pairs = SHIPPED_PAIRS if name in ("shipped", "A1") else POOL
    slow, stressed, allowed = name in ("A1", "A3"), name == "A4", None
    if name == "A2":
        # each pair's own result at the shipped rules, from 504 sessions before the first day
        first = max(1, days[0] - 520)
        solo = {}
        for spec in pairs:
            led, _ = run_pair(px, vix, spec, range(first, days[-1] + 1), plan, cost_x)
            solo[spec] = np.array([sum(led.net[i].values()) if i in led.net else 0.0 for i in range(days[-1] + 1)])
        chosen: dict[int, list[str]] = {}
        now: list[str] = []
        for i in days:
            q = (px.days[i][:4], (int(px.days[i][5:7]) - 1) // 3)
            p = (px.days[i - 1][:4], (int(px.days[i - 1][5:7]) - 1) // 3)
            if i == days[0] or q != p:
                past = {s: solo[s][max(0, i - 504) : i].sum() for s in pairs}
                now = [s for s in sorted(past, key=past.get, reverse=True) if past[s] > 0][:4]
            chosen[i] = now

        def allowed(spec, i):
            return spec in chosen[i]

    runs = [run_pair(px, vix, s, days, plan, cost_x, slow, stressed, allowed, delay) for s in pairs]
    return add([r[0] for r in runs]), [t for r in runs for t in r[1]]


# --- book B: stocks against their sector ETF ---


def fit(rs: np.ndarray, re: np.ndarray):
    """(s, beta, residuals) as the algo's residual_sscore; s None when the fit is unusable."""
    ve = ((re - re.mean()) ** 2).sum()
    if not ve > 0:
        return None
    beta = float(((re - re.mean()) * (rs - rs.mean())).sum() / ve)
    resid = rs - rs.mean() - beta * (re - re.mean())
    x = np.cumsum(resid)
    x0, x1 = x[:-1], x[1:]
    v0 = ((x0 - x0.mean()) ** 2).sum()
    if not v0 > 0:
        return None, beta, resid
    b = float(((x0 - x0.mean()) * (x1 - x1.mean())).sum() / v0)
    if not 0 < b < 1 or -math.log(b) * 252 <= KAPPA_MIN:
        return None, beta, resid
    a = x1.mean() - b * x0.mean()
    var = ((x1 - a - b * x0) ** 2).sum() / (len(x0) - 2)
    sd = math.sqrt(var / (1 - b * b))
    return ((float(x[-1]) - a / (1 - b)) / sd if sd > 0 else None), beta, resid


def signals(px: Prices, days: range, intraday: bool = False):
    """day -> stock -> (s, beta, residuals); a stock without 61 closes is left out that day."""
    out = {}
    ret = {}
    for sym in [*STOCK_ETF, *UNIVERSE]:
        c = px.close[sym]
        r = np.full(len(c), math.nan)
        r[1:] = np.log(c[1:] / c[:-1])
        if intraday:
            r = np.where(np.isnan(r), math.nan, np.log(c / px.open[sym]))
        ret[sym] = r
    for i in days:
        out[i] = {}
        for stock, etf in STOCK_ETF.items():
            rs, re = ret[stock][i - WINDOW + 1 : i + 1], ret[etf][i - WINDOW + 1 : i + 1]
            if np.isnan(rs).any() or np.isnan(re).any():
                continue
            f = fit(rs, re)
            if f:
                out[i][stock] = f
    return out


def book_b(px, vix, days, plan, cost_x, name="shipped", delay=0, sig=None):
    patient, no_news, stressed = name in ("B1", "B5"), name in ("B2", "B5"), name == "B4"
    band = 0.20 if patient else 0.05
    led, trades = Ledger(px, plan, cost_x), []
    side: dict[str, int] = {}
    opened: dict[str, int] = {}
    betas: dict[str, float] = {}
    for i in days:
        led.mark(i)
        known = i - delay
        today = sig.get(known) if known in sig else None
        if today is None:
            continue
        calm = vix[known - 1] < 20
        for stock in sorted(STOCK_ETF):
            if stock not in today or math.isnan(px.close[stock][i]):
                continue
            s, beta, resid = today[stock]
            if s is not None:
                betas[stock] = beta
            held = side.get(stock, 0)
            jump = no_news and bool((np.abs(resid[-5:]) > 3 * resid.std()).any())
            may_open = s is not None and not jump and not (stressed and calm)
            fresh = 0
            if may_open and abs(s) > 1.5:
                fresh = 1 if s < 0 else -1
            if patient:
                out = held and ((s is not None and s * held >= 0) or i - opened[stock] >= 20)
                want = (0 if out else held) if held else fresh
            elif s is None:
                want = 0
            elif (held > 0 and s <= -0.5) or (held < 0 and s >= 0.75):
                want = held
            else:
                want = fresh
            if want == held:
                continue
            if held:
                led.trade(i, stock, stock, -led.pos.get((stock, stock), 0.0))
                trades.append((px.days[opened[stock]], px.days[i], stock, held))
                side[stock] = 0
            if want:
                dollars = whole(LEG_B, px.raw[stock][i])
                if dollars > 0:
                    led.trade(i, stock, stock, want * dollars)
                    side[stock], opened[stock] = want, i
        for etf, names in UNIVERSE.items():
            want = {s: -betas.get(s, 1.0) * led.pos.get((s, s), 0.0) for s in names.split()}
            have = {s: led.pos.get((s, etf), 0.0) for s in names.split()}
            price = px.raw[etf][i]
            target, now = round(sum(want.values()) / price) * price, sum(have.values())
            if abs(target - now) < price / 2 or (
                target and abs(now) > price / 2 and abs(target - now) < max(price, band * abs(target))
            ):
                target = now  # no order today
            # one netted order; each stock's share of the hedge follows its own need, the rounding
            # is spread evenly over the names that have one
            live = [s for s in want if want[s] or have[s]]
            if not live:
                continue
            gap = (target - sum(want.values())) / len(live)
            split = {s: want[s] + gap - have[s] for s in live}
            if target == now:
                for s, x in split.items():  # only whose hedge it is changes
                    led.pos[(s, etf)] = have[s] + x
            else:
                led.order(i, etf, target - now, split)
    return led, trades


def book_b6(px, days, plan, cost_x, delay=0, sig=None):
    led, trades = Ledger(px, plan, cost_x), []
    held: dict[str, dict[str, int]] = {e: {} for e in UNIVERSE}
    opened: dict[str, int] = {}
    for n, i in enumerate(days):
        led.mark(i)
        if (n - delay) % 5 or n < delay:
            continue
        today = sig.get(i - delay, {})
        for etf, names in UNIVERSE.items():
            score = {s: float(today[s][2][-5:].sum() / today[s][2].std()) for s in names.split() if s in today}
            if len(score) < 4:
                continue
            want = {min(score, key=score.get): 1, max(score, key=score.get): -1}
            for s, k in list(held[etf].items()):
                if want.get(s) != k:
                    led.trade(i, s, s, -led.pos.get((s, s), 0.0))
                    trades.append((px.days[opened[s]], px.days[i], s, k))
                    del held[etf][s]
            for s, k in want.items():
                if s not in held[etf]:
                    dollars = whole(LEG_B, px.raw[s][i])
                    if dollars > 0:
                        led.trade(i, s, s, k * dollars)
                        held[etf][s], opened[s] = k, i
    return led, trades


# --- results ---


def summary(px: Prices, led: Ledger, trades: list, days: range) -> dict:
    daily = np.array([sum(led.net[i].values()) if i in led.net else 0.0 for i in days])
    years, groups = defaultdict(float), defaultdict(float)
    for i, v in zip(days, daily, strict=True):
        years[px.days[i][:4]] += v
    for by in led.net.values():
        for g, v in by.items():
            groups[g] += v
    sd = daily.std(ddof=1)
    # Newey-West, 10 lags: positions last days
    x = daily - daily.mean()
    lrv = (x @ x + 2 * sum((1 - k / 11) * (x[k:] @ x[:-k]) for k in range(1, 11))) / len(x)
    return {
        "net": daily.sum(),
        "gross": led.gross,
        "costs": led.costs,
        "trades": len(trades),
        "bp": 1e4 * led.gross / led.traded if led.traded else 0.0,
        "cost_bp": 1e4 * led.costs / led.traded if led.traded else 0.0,
        "sharpe": daily.mean() / sd * math.sqrt(252) if sd else 0.0,
        "t": daily.mean() / math.sqrt(lrv / len(x)) if lrv > 0 else 0.0,
        "best_day": daily.max(),
        "best_year": max(years.values()),
        "best_group": max(groups.values(), default=0.0),
        "years_up": f"{sum(v > 0 for v in years.values())}/{len(years)}",
        "years": dict(years),
        "daily": daily,
    }


def line(name: str, r: dict) -> str:
    return (
        f"{name:10s} net ${r['net']:9,.0f}  gross ${r['gross']:9,.0f}  costs ${r['costs']:8,.0f}  trades {r['trades']:6d}  "
        f"gross {r['bp']:+5.1f} vs cost {r['cost_bp']:4.1f} bp of each $ traded  Sharpe {r['sharpe']:+.2f}  t {r['t']:+.2f}  "
        f"years up {r['years_up']}"
    )


def load(folder: str):
    etfs = {x for p in POOL for x in p.split(":")}
    px = Prices(folder, sorted(etfs | set(STOCK_ETF) | set(UNIVERSE) | {"VIX"}))
    vix = px.close["VIX"].copy()
    for i in range(1, len(vix)):
        if math.isnan(vix[i]):
            vix[i] = vix[i - 1]
    return px, vix


def run(px, vix, days, names, plan="tiered", cost_x=1.0, delay=0, cache=None):
    """{name: (summary, trades)}; names 'A', 'B' = the shipped books."""
    cache = {} if cache is None else cache
    out = {}
    for name in names:
        if name[0] == "A":
            led, trades = book_a(px, vix, days, plan, cost_x, "shipped" if name == "A" else name, delay)
        else:
            kind = "intraday" if name == "B3" else "daily"
            if kind not in cache:
                cache[kind] = signals(px, days, kind == "intraday")
            if name == "B6":
                led, trades = book_b6(px, days, plan, cost_x, delay, cache[kind])
            else:
                led, trades = book_b(px, vix, days, plan, cost_x, "shipped" if name == "B" else name, delay, cache[kind])
        out[name] = (summary(px, led, trades, days), trades)
    return out


CANDIDATES = {"A": ["A1", "A2", "A3", "A4"], "B": ["B1", "B2", "B3", "B4", "B5", "B6"]}


def picks(results: dict) -> dict[str, str | None]:
    out = {}
    for book, names in CANDIDATES.items():
        ok = [n for n in names if results[n][0]["net"] > max(0.0, results[book][0]["net"])]
        out[book] = max(ok, key=lambda n: results[n][0]["t"]) if ok else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="H-PAIRS2 (see the docstring)")
    ap.add_argument("data")
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--tune", action="store_true")
    what.add_argument("--judge", action="store_true")
    ap.add_argument("--fixed", action="store_true", help="print the Fixed plan instead (never decides)")
    ap.add_argument("--delay", action="store_true", help="fill one session after the signal (never decides)")
    args = ap.parse_args()
    px, vix = load(args.data)
    plan, delay = "fixed" if args.fixed else "tiered", int(args.delay)
    tune = px.span(*TUNE)
    names = ["A", *CANDIDATES["A"], "B", *CANDIDATES["B"]]
    own = sum(len(v) for v in CANDIDATES.values())
    tuned = run(px, vix, tune, names)
    chosen = picks(tuned)
    if args.tune:
        shown = tuned if plan == "tiered" and not delay else run(px, vix, tune, names, plan, 1.0, delay)
        print(f"TUNE {px.days[tune[0]]}..{px.days[tune[-1]]}, {plan}{', filled a day later' if delay else ''}")
        for n in names:
            print(line(n, shown[n][0]))
        print("picks (Tiered, same-day):", {k: v or "none: FAIL at tune" for k, v in chosen.items()})
        return
    days = px.span(*JUDGE)
    print(f"JUDGE {px.days[days[0]]}..{px.days[days[-1]]}, {plan}{', filled a day later' if delay else ''}")
    n = PRIOR_VARIANTS + own
    for book, pick in chosen.items():
        res = run(px, vix, days, [book, *([pick] if pick else [])], plan, 1.0, delay)
        print(line(f"{book} shipped", res[book][0]))
        print("   by year:", " ".join(f"{y} {v:+.0f}" for y, v in res[book][0]["years"].items()))
        if not pick:
            print(f"   book {book}: FAIL at tune, no candidate judged")
            continue
        r = res[pick][0]
        print(line(pick, r))
        print("   by year:", " ".join(f"{y} {v:+.0f}" for y, v in r["years"].items()))
        dear = run(px, vix, days, [pick], plan, 1.5, delay)[pick][0]["net"]
        checks = {
            "net > 0": r["net"] > 0,
            "more than shipped": r["net"] > res[book][0]["net"],
            "costs x 1.5": dear > 0,
            "without best day": r["net"] - r["best_day"] > 0,
            "without best year": r["net"] - r["best_year"] > 0,
            "without best pair / stock": r["net"] - r["best_group"] > 0,
            "60 trades": r["trades"] >= 60,
        }
        print("  ", ", ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in checks.items()))
        verdict = "PASS" if all(checks.values()) else "FAIL"
        print(f"   {pick}: {verdict} (t {r['t']:.2f} beside a bar of {t_bar(n):.2f} for {n} variants)")


if __name__ == "__main__":
    main()
