#!/usr/bin/env python3
"""H-DM2 (REGISTRY R126, R127): is there a better etf_dual_momentum than the shipped one? No: FAIL.

DATA. Yahoo daily closes adjusted for dividends and splits, one JSON per symbol as its chart endpoint returns it
(--stage fetch). Stand-ins where a fund didn't exist yet: BIL before 2007-05 = the 13-week bill (^IRX, yesterday's
yield) less 0.1357% a year; IEF before 2002-07 = a par bond of 8.5 years priced off ^TNX every day (2002-26: daily
correlation with IEF 0.95, volatility 6.7% vs 6.8%, 0.5% a year less return); before 2003 mutual funds stand in for
the stock ETFs. VFINX vs the S&P 500 with dividends, 1988-2026: 11.17% vs 11.32% a year.

SIMULATION. backtest/daily/engine.py: decided and filled at the close, earning from the next session, 7 bp per traded leg
($1 commission on $2,000 plus a 2 bp half-spread). A holding is left to drift until the decision changes.

RULE (written 2026-12-28 before any price was read; the history itself is well known, which no split cures).
  tune 2003-2016, judge A 1989-2002 (never read in this repo), judge B 2017-01..2026-12-24 (read by earlier tests).
  Seven candidates, each one change to the shipped rule (SCHX / EFA, else IEF; mean of the 42, 126 and 252 session
  returns; 1% margin; decided every day) but the last, which joins two:
    MONTHLY       decides on each month's first session only
    SAFE          out of stocks, holds IEF only while its score beats BIL's, else BIL
    USFIRST       the T-bill test reads the US fund's score only (Antonacci's order)
    NOINTL        the US fund or bonds, no foreign fund
    WIDE          2% margin
    SPLIT         each window decides a third of the money
    SAFE+MONTHLY  both
  Pick on tune: the highest mean net Sharpe over TUNE_PAIRS, if above shipped's. It is judged once, and PASSES when in
  BOTH windows, against shipped:
    1 more total return after costs on the headline pair      2 a max drawdown at most 2 points deeper
    3 the mean daily difference is > 0 in both halves, before costs, at 1.5 x the costs and without its best day
    4 a higher Sharpe on more than half of the pairs
  Beside it, not decisive: t of the monthly differences with multiplicity's bar; holding the US fund; 60/40.
  Amended after the data check and before any strategy ran: judge A was to start in 1986, but Yahoo lacks some fund
  distributions up to 1987, so it starts in 1989.

RESULT. Tune: SAFE+MONTHLY 0.634 (MONTHLY 0.633) against 0.603 for shipped. Judge: FAIL in both windows. A year after costs
and the worst drawdown, headline pair:
                       A 1989-2002       B 2017-2026
    shipped           15.2%   22%        7.9%   26%
    SAFE+MONTHLY      12.8%   20%        7.8%   36%
    hold the US fund  11.1%   48%       14.4%   34%
    60/40             10.7%   25%        9.2%   22%
The gaps are within luck (t -1.61 and -0.03 against a bar of 2.7): not better, rather than proven worse. Which session
of the month decides moves B's result by up to five points a year (session 1 was the worst of 1 to 20), and 4 of
the 20 return more than shipped in both windows: about luck. A second, independent rebuild gave the same numbers within 0.03 points. Both windows
are read now: another variant judged on them is data mining.

DIVIDENDS (R127, --stage dividends; measured after the judge). The live algo scores IB's TRADES bars, which leave
dividends out, so BIL's score is about 0 and "beats T-bills" reads "above zero". The tested rule has them in. Neither
is clearly better: without them the mean Sharpe is 0.567 against 0.603 in 2003-16 (better on 2 of 8 pairs) and 0.313
against 0.233 in 2017-26 (7 of 8; SCHX / EFA 9.2% against 7.9% a year).

IB'S OWN BARS (--stage ib, 2026-12-28; a check of the same rules on the live algo's data source, over days judge B had
read, so it confirms the numbers and is no new evidence). IB has IEF from 2017-08, so 2018-08-06..2026-12-28, a year
after costs (max drawdown), SCHX / EFA: shipped 7.0% (26%), SAFE+MONTHLY 6.5% (36%), shipped without dividends in
its score (as live) 8.5% (26%), holding SCHX 13.7% (34%). SPY / EFA: 5.0% (33%), 7.5% (35%), 6.3% (32%), 13.8% (34%).
So the pick is behind on the traded pair and ahead on SPY / EFA, at a deeper drawdown.
FAULT in IB's bars: SCHX halves on 2022-02-11 (a split not applied to the days before), in adjusted and TRADES bars
alike. Unrepaired it reads as a 50% fall (max drawdown 61%); this stage repairs it. Other SCHX studies on IB daily
bars that cross that day (backtest/data/dm_adj) have it too. The live algo only looks a year back: not affected.

The scripts that ran the tune and the judge were joined into this file afterwards; it gives the same numbers.

Usage (repo root; --data defaults to backend/backtest/data/dm_judge):
  python research/judges/dm_judge.py --stage fetch       20 daily series, about a minute
  python research/judges/dm_judge.py --stage tune        shipped and the seven candidates, the pick
  python research/judges/dm_judge.py --stage judge       the pick against shipped, judge A and B
  python research/judges/dm_judge.py --stage dividends   shipped with and without dividends in its score
  python research/judges/dm_judge.py --stage ib          the same rules on IB's daily bars (--ib-data), fetched first
      with the backend up, from backend/ (again without --adjusted into <dir>/raw):
      python -m backtest fetch --data backtest/data/dm_ib/adj --symbols SPY,SCHX,EFA,IEF,BIL --days 1 --daily "20 Y" --adjusted
"""

import argparse
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "backend", "backtest", "data", "dm_judge")
sys.path.insert(0, os.path.join(ROOT, "backend"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multiplicity  # noqa: E402
from backtest import columnar  # noqa: E402
from backtest.daily import engine as daily  # noqa: E402

FUNDS = ["SPY", "QQQ", "IWM", "DIA", "MDY", "SCHX", "EFA", "EWJ", "EZU", "EEM", "IEF", "BIL",
         "VFINX", "VWIGX", "FOSFX", "PRITX", "VEURX", "VPACX"]  # fmt: skip
YIELDS = ["^IRX", "^TNX"]
BIL_FEE, BOND_YEARS, COST_BPS = 0.001357, 8.5, 7.0
VARIANTS = 14  # the t's bar: 7 on the daily set before this test, 7 its own

TUNE = ("2003-01-01", "2016-12-31")
TUNE_PAIRS = [("SPY", "EFA"), ("SPY", "EWJ"), ("SPY", "EZU"), ("SPY", "EEM"), ("QQQ", "EFA"), ("IWM", "EFA"),
              ("DIA", "EFA"), ("MDY", "EFA")]  # fmt: skip
# window -> first day, last day, pairs (the first is the headline)
JUDGE = {
    "A": ("1989-01-01", "2002-12-31", [("VFINX", f) for f in ("VWIGX", "FOSFX", "PRITX", "VEURX", "VPACX")]),
    "B": ("2017-01-01", "2026-12-24", [("SCHX", "EFA"), *TUNE_PAIRS]),
}
LATER = {"VEURX": "1991-07-01", "VPACX": "1991-07-01"}  # funds of 1990-06: a year of history first

# etf_dual_momentum as shipped at 74451bb (2026-12-28): the reference, so it stays when the algo changes
SHIPPED = {"windows": (42, 126, 252), "margin": 0.01, "monthly": False, "safe": False, "us_first": False,
           "us_only": False, "split": False, "scores": ""}  # fmt: skip
CANDIDATES = {
    "MONTHLY": {"monthly": True},
    "SAFE": {"safe": True},
    "USFIRST": {"us_first": True},
    "NOINTL": {"us_only": True},
    "WIDE": {"margin": 0.02},
    "SPLIT": {"split": True},
    "SAFE+MONTHLY": {"safe": True, "monthly": True},
}
PICK = "SAFE+MONTHLY"
TBILLS = "TBILLS"  # BIL as a holding: under its own name the engine would trade it for free


# --- data -----------------------------------------------------------------------------------------


def fetch(folder: str) -> None:
    os.makedirs(folder, exist_ok=True)
    for s in FUNDS + YIELDS:
        url = ("https://query1.finance.yahoo.com/v8/finance/chart/" + urllib.parse.quote(s)
               + f"?period1=0&period2={int(time.time())}&interval=1d&events=div%2Csplit")  # fmt: skip
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r:
            body = r.read()
        print(s, len(json.loads(body)["chart"]["result"][0]["timestamp"]), "days")
        with open(os.path.join(folder, s.replace("^", "_") + ".json"), "wb") as f:
            f.write(body)
        time.sleep(3)


def load(folder: str, symbol: str, dividends: bool = True) -> dict[date, float]:
    with open(os.path.join(folder, symbol.replace("^", "_") + ".json")) as f:
        r = json.load(f)["chart"]["result"][0]
    off = r["meta"].get("gmtoffset") or 0
    kind = r["indicators"]
    closes = kind["adjclose"][0]["adjclose"] if dividends else kind["quote"][0]["close"]
    out = {}
    for t, c in zip(r["timestamp"], closes, strict=True):
        if c is not None:
            d = time.gmtime(t + off)
            out[date(d.tm_year, d.tm_mon, d.tm_mday)] = float(c)
    return out


def carried(series: dict[date, float], days: list[date]) -> list[float | None]:
    """The last value known on each of ``days``."""
    out, known, i, last = [], sorted(series), 0, None
    for d in days:
        while i < len(known) and known[i] <= d:
            last = series[known[i]]
            i += 1
        out.append(last)
    return out


def bill_index(yields: list[float | None], days: list[date]) -> list[float]:
    """Total return of T-bills at yesterday's discount yield (percent), less BIL's fee."""
    out = [1.0]
    for i in range(1, len(days)):
        y = (yields[i - 1] or 0.0) / 100
        out.append(out[-1] * (1 + (365 * y / (360 - 91 * y) - BIL_FEE) * (days[i] - days[i - 1]).days / 365))
    return out


def bond_index(yields: list[float], days: list[date], years: float = BOND_YEARS) -> list[float]:
    """Total return of a par bond bought each day at that day's yield (percent) and sold the next session."""
    out = [1.0]
    for i in range(1, len(days)):
        y0, y1, dt = yields[i - 1] / 100, yields[i] / 100, (days[i] - days[i - 1]).days / 365.25
        shrink = (1 + y1 / 2) ** (-2 * (years - dt))
        out.append(out[-1] * (y0 / 2 * (1 - shrink) / (y1 / 2) + shrink + y0 * dt))
    return out


def splice(fund: list[float | None], stand_in: list[float]) -> list[float | None]:
    """The stand-in, scaled to meet the fund's first price, then the fund."""
    first = next(i for i, p in enumerate(fund) if p is not None)
    return [p * fund[first] / stand_in[first] for p in stand_in[:first]] + fund[first:]


def panel(folder: str) -> tuple[list[date], dict[str, list[float | None]]]:
    """Days and closes. ``raw:SYM`` is the close without dividends (what IB's TRADES bars hold), for --stage dividends."""
    raw = {s: load(folder, s) for s in FUNDS}
    days = sorted(raw["VFINX"])
    prices = {s: [raw[s].get(d) for d in days] for s in FUNDS}
    bill = carried({d: y for d, y in load(folder, "^IRX", False).items() if y >= 0}, days)
    note = carried({d: y for d, y in load(folder, "^TNX", False).items() if y > 0}, days)
    prices["BIL"] = splice(prices["BIL"], bill_index(bill, days))
    prices["IEF"] = splice(prices["IEF"], bond_index(note, days))
    prices[TBILLS] = prices["BIL"]
    for s in FUNDS[:12]:
        plain = load(folder, s, False)
        prices["raw:" + s] = [plain.get(d) for d in days]
    flat = prices["raw:BIL"]  # before BIL there was no price to rise: T-bills without their interest
    prices["raw:BIL"] = splice(flat, [1.0] * len(days))
    prices["raw:IEF"] = prices["IEF"]  # never scored by the shipped rule
    return days, prices


IB_DATA = os.path.join(ROOT, "backend", "backtest", "data", "dm_ib")
IB_FUNDS = ["SPY", "SCHX", "EFA", "IEF", "BIL"]
# symbol -> (last day IB leaves unadjusted, split ratio): see FAULT above
IB_SPLITS = {"SCHX": (date(2022, 2, 10), 2.0)}


def ib_panel(folder: str) -> tuple[list[date], dict[str, list[float]]]:
    """``panel`` from IB's daily bars: <folder>/adj (with dividends) and <folder>/raw (TRADES, as the algo reads)."""
    series = {}
    for kind, prefix in (("adj", ""), ("raw", "raw:")):
        for s in IB_FUNDS:
            until, ratio = IB_SPLITS.get(s, (date.min, 1.0))
            rows = columnar.dict_rows(os.path.join(folder, kind, "1day", s + ".csv"))
            bars = {date.fromisoformat(str(r["date"])[:10]): float(r["close"]) for r in rows}
            series[prefix + s] = {d: c / ratio if d <= until else c for d, c in bars.items()}
    days = sorted(set.intersection(*(set(x) for x in series.values())))
    prices = {s: [x[d] for d in days] for s, x in series.items()}
    prices[TBILLS] = prices["BIL"]
    return days, prices


# --- the rule -------------------------------------------------------------------------------------


def decide(score: dict[str, float], holding: str | None, us: str, risk: list[str], v: dict) -> str:
    """One decision, in the order of EtfDualMomentumAlgo._pick_target."""
    margin = v["margin"]
    winner = max(risk, key=lambda s: score[s])
    if holding in risk and winner != holding and score[winner] - score[holding] < margin:
        winner = holding
    excess = score[us if v["us_first"] else winner] - score["BIL"]
    if excess > margin:
        return winner
    if excess >= -margin and holding in risk:
        return holding
    if not v["safe"]:
        return "IEF"
    bonds = score["IEF"] - score["BIL"]
    if abs(bonds) <= margin:
        return holding if holding in ("IEF", TBILLS) else "IEF"
    return "IEF" if bonds > 0 else TBILLS


def rule(us: str, foreign: str, **changes) -> daily.Strategy:
    v = SHIPPED | changes
    risk = [us] if v["us_only"] else [us, foreign]
    votes = [(n,) for n in v["windows"]] if v["split"] else [v["windows"]]

    def strategy(ctx: daily.Context) -> dict[str, float]:
        held = ctx.state.get("held")
        if held and v["monthly"] and ctx.dates[ctx.i].month == ctx.dates[ctx.i - 1].month:
            return dict(ctx.held)
        new = []
        for windows, holding in zip(votes, held or [None] * len(votes), strict=True):
            score = {}
            for s in {*risk, "IEF", "BIL"}:
                returns = [ctx.ret(v["scores"] + s, n) for n in windows]
                if None in returns:
                    return dict(ctx.held)
                score[s] = sum(returns) / len(returns)
            new.append(decide(score, holding, us, risk, v))
        if new == held:
            return dict(ctx.held)  # nothing to trade: let it drift
        ctx.state["held"] = new
        out: dict[str, float] = {}
        for s in new:
            out[s] = out.get(s, 0.0) + 1 / len(votes)
        return out

    return strategy


def sixty_forty(us: str) -> daily.Strategy:
    def strategy(ctx: daily.Context) -> dict[str, float]:
        if ctx.held and ctx.dates[ctx.i].month == ctx.dates[ctx.i - 1].month:
            return dict(ctx.held)
        return {us: 0.6, "IEF": 0.4}

    return strategy


def run(days, prices, name: str, pair: tuple[str, str], start: str, end: str, cost: float = COST_BPS) -> daily.Result:
    """``name``: shipped, a candidate, hold, 60/40 or no dividends."""
    if name == "hold":
        strategy = lambda ctx: {pair[0]: 1.0}  # noqa: E731
    elif name == "60/40":
        strategy = sixty_forty(pair[0])
    elif name == "no dividends":
        strategy = rule(*pair, scores="raw:")
    else:
        strategy = rule(*pair, **CANDIDATES.get(name, {}))
    out = daily.backtest(days, prices, strategy, date.fromisoformat(start), date.fromisoformat(end), "daily", cost)
    if out.unpriced:
        raise SystemExit(f"{name} {pair}: {out.unpriced_warnings()}")
    return out


# --- the stages -----------------------------------------------------------------------------------

_panel: tuple = ()


def _init(folder: str) -> None:
    global _panel
    _panel = panel(folder)


def _job(job: tuple):
    return job, run(*_panel, *job)


def run_all(folder: str, jobs: list[tuple]) -> dict:
    with ProcessPoolExecutor(initializer=_init, initargs=(folder,)) as pool:
        return dict(pool.map(_job, jobs))


def monthly_t(new: daily.Result, old: daily.Result) -> tuple[float, int]:
    """(t, df) of the monthly return differences."""
    months: dict[tuple[int, int], list[float]] = {}
    for d, a, b in zip(new.dates, new.returns, old.returns, strict=True):
        m = months.setdefault((d.year, d.month), [1.0, 1.0])
        m[0] *= 1 + a
        m[1] *= 1 + b
    diff = [a - b for a, b in months.values()]
    mean = sum(diff) / len(diff)
    sd = math.sqrt(sum((x - mean) ** 2 for x in diff) / (len(diff) - 1))
    return mean / sd * math.sqrt(len(diff)), len(diff) - 1


def mean_gap(new: daily.Result, old: daily.Result) -> float:
    return sum(a - b for a, b in zip(new.returns, old.returns, strict=True)) / len(new.returns)


def conditions(new, old, free, dear, sharpes) -> dict[str, bool]:
    """The pass rule in one window. ``free`` / ``dear``: (new, old) at no and at 1.5 x costs; ``sharpes``: (new, old) a pair."""
    a, b = new.stats(), old.stats()
    gap = [x - y for x, y in zip(new.returns, old.returns, strict=True)]
    half = len(gap) // 2
    return {
        "more total return": a["total"] > b["total"],
        "drawdown at most 2 points deeper": a["max_dd"] <= b["max_dd"] + 0.02,
        "ahead in the first half": sum(gap[:half]) > 0,
        "ahead in the second half": sum(gap[half:]) > 0,
        "ahead before costs": mean_gap(*free) > 0,
        "ahead at 1.5 x costs": mean_gap(*dear) > 0,
        "ahead without the best day": sum(gap) - max(gap) > 0,
        "Sharpe up on most pairs": sum(x > y for x, y in sharpes) > len(sharpes) / 2,
    }


def tune(folder: str) -> str | None:
    names = ["shipped", *CANDIDATES, "hold"]
    got = run_all(folder, [(n, p, *TUNE) for n in names for p in TUNE_PAIRS])
    mean = {n: sum(got[(n, p, *TUNE)].stats()["sharpe"] for p in TUNE_PAIRS) / len(TUNE_PAIRS) for n in names}
    for n in sorted(names, key=mean.__getitem__, reverse=True):
        print(f"  {n:13} mean Sharpe {mean[n]:.3f}")
    best = max(CANDIDATES, key=mean.__getitem__)
    pick = best if mean[best] > mean["shipped"] else None
    print("pick:", pick or "none beats shipped: FAIL")
    return pick


def judge(folder: str, pick: str = PICK) -> bool:
    jobs = []
    for first, last, pairs in JUDGE.values():
        for p in pairs:
            jobs += [(n, p, LATER.get(p[1], first), last) for n in ("shipped", pick, "hold")]
        jobs += [(n, pairs[0], first, last, c) for n in ("shipped", pick) for c in (0.0, 1.5 * COST_BPS)]
        jobs.append(("60/40", pairs[0], first, last))
    got, passed = run_all(folder, jobs), True
    for window, (first, last, pairs) in JUDGE.items():
        head = pairs[0]
        print(f"\njudge {window} {first}..{last}, {head[0]} / {head[1]}")
        for n in ("shipped", pick, "hold", "60/40"):
            s = got[(n, head, first, last)].stats()
            print(f"  {n:13} {s['cagr']:6.1%} a year  total {s['total']:7.1%}  Sharpe {s['sharpe']:.2f}  max drawdown {s['max_dd']:.1%}")
        at = lambda n, *c: got[(n, head, first, last, *c)]  # noqa: B023, E731
        t, df = monthly_t(at(pick), at("shipped"))
        print(f"  monthly differences: t {t:.2f}, bar {multiplicity.t_bar(VARIANTS, df):.2f}")
        sharpes = [[got[(n, p, LATER.get(p[1], first), last)].stats()["sharpe"] for n in (pick, "shipped")] for p in pairs]
        dear = 1.5 * COST_BPS
        for name, ok in conditions(at(pick), at("shipped"), (at(pick, 0.0), at("shipped", 0.0)),
                                   (at(pick, dear), at("shipped", dear)), sharpes).items():  # fmt: skip
            print(f"    {'yes' if ok else 'NO '} {name}")
            passed &= ok
    print("\nverdict:", "PASS" if passed else "FAIL")
    return passed


def dividends(folder: str) -> None:
    first, last, pairs = JUDGE["B"]
    spans = [(*TUNE, TUNE_PAIRS), (first, last, pairs)]
    got = run_all(folder, [(n, p, a, b) for a, b, ps in spans for p in ps for n in ("shipped", "no dividends")])
    for a, b, ps in spans:
        print(f"\n{a}..{b}: a year / Sharpe with dividends in the score, then without")
        for p in ps:
            x, y = (got[(n, p, a, b)].stats() for n in ("shipped", "no dividends"))
            print(f"  {p[0] + ' / ' + p[1]:11} {x['cagr']:6.1%} {x['sharpe']:5.2f}   {y['cagr']:6.1%} {y['sharpe']:5.2f}")
        x, y = ([got[(n, p, a, b)].stats()["sharpe"] for p in TUNE_PAIRS] for n in ("shipped", "no dividends"))
        print(f"  mean Sharpe of the {len(x)} tune pairs {sum(x) / len(x):.3f} / {sum(y) / len(y):.3f}; without is better on"
              f" {sum(j > i for i, j in zip(x, y, strict=True))}")  # fmt: skip


def ib(folder: str) -> None:
    days, prices = ib_panel(folder)
    first, last = days[253].isoformat(), days[-1].isoformat()  # a year of history before the first decision
    for pair in (("SCHX", "EFA"), ("SPY", "EFA")):
        print(f"\n{first}..{last} {pair[0]} / {pair[1]}")
        for name in ("shipped", "no dividends", PICK, "hold"):
            s = run(days, prices, name, pair, first, last).stats()
            print(f"  {name:13} {s['cagr']:6.1%} a year  Sharpe {s['sharpe']:.2f}  max drawdown {s['max_dd']:.1%}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=["fetch", "tune", "judge", "dividends", "ib"], required=True)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--ib-data", default=IB_DATA)
    args = ap.parse_args()
    if args.stage == "ib":
        ib(args.ib_data)
        return 0
    {"fetch": fetch, "tune": tune, "judge": judge, "dividends": dividends}[args.stage](args.data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
