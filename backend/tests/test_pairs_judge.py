"""research/judges/pairs_judge.py and pairs_pit_judge.py: the score is the algo's own, the books add up, nothing
later than a day changes it, and the second judge takes its stocks from the index of that day."""

import csv
import math
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research" / "judges"))
import pairs_judge as judge  # noqa: E402
import pairs_pit_judge as pit  # noqa: E402

N = 420


def _save(path, days, closes, volume=1e6):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["date", "open", "high", "low", "close", "volume"])
        out.writerows([d, c, c, c, c, volume] for d, c in zip(days, closes, strict=True))


def _walk(rng, sd, n=N):
    return np.cumsum(rng.normal(0, sd, n))


@pytest.fixture
def market(tmp_path):
    """Random walks for every symbol pairs_judge reads; VIX swings around 20."""
    rng = np.random.default_rng(4)
    days = [str(date(2006, 1, 2) + timedelta(days=i)) for i in range(N)]
    etfs = {x for p in judge.POOL for x in p.split(":")} | set(judge.UNIVERSE)
    made = {e: 4 + _walk(rng, 0.01) for e in sorted(etfs)}
    for stock, etf in judge.STOCK_ETF.items():
        made[stock] = made[etf] + _walk(rng, 0.012)
    for sym, logs in made.items():
        _save(tmp_path / "1day" / f"{sym}.csv", days, np.exp(logs))
    _save(tmp_path / "1day" / "VIX.csv", days, 20 + 5 * np.sin(np.arange(N) / 15))
    return tmp_path


def test_the_judges_score_is_the_algos():
    import pairs_stat_arb_algo as ps

    rng = np.random.default_rng(1)
    usable = 0
    for _ in range(60):
        etf = np.exp(4 + _walk(rng, 0.01, 61))
        stock = etf * np.exp(rng.normal(0, 0.01, 61).cumsum() * 0.3 + rng.normal(0, 0.01, 61))
        mine = judge.fit(np.diff(np.log(stock)), np.diff(np.log(etf)))
        algo = ps.residual_sscore(list(stock), list(etf))
        if algo is None:
            assert mine is None or mine[0] is None
        else:
            usable += 1
            assert mine[:2] == pytest.approx(algo)
    assert usable > 20


def test_the_books_add_up_and_no_number_is_nan(market):
    px, vix = judge.load(str(market))
    days = range(300, N)
    names = ["A", "A1", "A2", "A3", "A4", "B", "B1", "B2", "B3", "B4", "B5", "B6"]
    results = judge.run(px, vix, days, names)
    for name, (r, _) in results.items():
        assert math.isfinite(r["net"]), name
        assert r["net"] == pytest.approx(r["gross"] - r["costs"], abs=1e-6), name
    opened = {px.days.index(t[0]) for t in results["B4"][1]}
    assert opened and all(vix[i - 1] >= 20 for i in opened)


def test_a_day_is_decided_without_the_days_after_it(market):
    px, vix = judge.load(str(market))
    days, cut = range(300, N), 360
    before = judge.run(px, vix, days, ["A3", "B4"])
    for sym in px.close:
        for series in (px.close[sym], px.last[sym], px.open[sym], px.raw[sym]):
            series[cut + 1 :] *= 1.3
    after = judge.run(px, vix, days, ["A3", "B4"])
    for name in before:
        n = cut - days[0] + 1
        assert list(before[name][0]["daily"][:n]) == list(after[name][0]["daily"][:n]), name


def test_the_second_judge_uses_the_index_of_the_day_without_the_61(tmp_path, capsys):
    rng = np.random.default_rng(2)
    days = [str(date(2007, 1, 1) + timedelta(days=i)) for i in range(N)]
    etf = {e: 4 + _walk(rng, 0.01) for e in pit.ETFS}
    for e, logs in etf.items():
        _save(tmp_path / "sector_adj" / "1day" / f"{e}.csv", days, np.exp(logs))
    for sym, e in {"AAA": "XLK", "BBB": "XLE", "BAC": "XLF", "OUT": "XLU"}.items():
        c = np.exp(etf[e] + _walk(rng, 0.004))
        if sym == "BBB":
            c[200] *= 0.5  # a bad print, undone the next day
        _save(tmp_path / "sp500px" / "1day" / f"{sym}.csv", days, c)
    _save(tmp_path / "vix" / "1day" / "VIX.csv", days, np.full(N, 25.0))
    (tmp_path / "sp500").mkdir()
    (tmp_path / "sp500" / "components.csv").write_text(
        'date,tickers\n2006-01-01,"AAA,BBB,BAC,OUT,GONE"\n2007-10-01,"AAA,BBB,BAC,GONE"\n'
    )
    m = pit.Market(str(tmp_path))
    assert m.dropped == 1 and math.isnan(m.close["BBB"][200])
    # BAC is one of the 61, OUT has left the index, GONE has no bars
    assert m.universe(260)[0].get("AAA") == "XLK" and "BAC" not in m.universe(260)[0]
    chosen, share = m.universe(N - 1)
    assert set(chosen) <= {"AAA", "BBB"} and share == 0.75
    result = pit.judge(str(tmp_path), days[300])
    assert set(result["checks"].values()) <= {True, False}
    assert "PASS" in capsys.readouterr().out or not all(result["checks"].values())


def test_the_second_judge_pays_fees_on_the_price_really_traded(tmp_path, monkeypatch):
    """R120 took them from split-adjusted prices: about $47 an order for NVDA in 2008 instead of about $1."""
    days = [str(date(2008, 1, 1) + timedelta(days=i)) for i in range(20)]
    for e in pit.ETFS:
        _save(tmp_path / "sector_adj" / "1day" / f"{e}.csv", days, np.full(20, 50.0))
    _save(tmp_path / "sp500px" / "1day" / "AAA.csv", days, np.full(20, 0.5))
    _save(tmp_path / "vix" / "1day" / "VIX.csv", days, np.full(20, 25.0))
    (tmp_path / "sp500").mkdir()
    (tmp_path / "sp500" / "components.csv").write_text("date,tickers\n2006-01-01,AAA\n")
    splits = tmp_path / "splits.json"
    splits.write_text(f'{{"AAA": [["{days[10]}", 4.0], ["2024-06-10", 10.0]]}}')
    monkeypatch.setattr(pit, "SPLITS", str(splits))

    def cost(m, i):
        led = judge.Ledger(m, "tiered", 1.0)
        led.trade(i, "AAA", "AAA", 2000.0)
        return led.costs

    m, old = pit.Market(str(tmp_path)), pit.Market(str(tmp_path), adjusted_fees=True)
    assert (
        m.raw["AAA"][9] == 20.0 and m.raw["AAA"][10] == 5.0
    )  # from the ex-date on, one split fewer
    assert m.raw["XLK"][0] == 50.0 and list(m.close["AAA"]) == list(old.close["AAA"])
    assert cost(m, 9) < 1.5 and cost(old, 9) > 40
