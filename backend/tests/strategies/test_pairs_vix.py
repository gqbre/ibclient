"""pairs_stat_arb's residual book opens a stock only after a session VIX closed at 20 or more (REGISTRY R119)."""

import asyncio
from datetime import datetime

import pytest

from app.core.market_calendar import NY
from tests.algo_shared.test_algos import _residual_market, daily_bars


@pytest.mark.parametrize(
    ("vix", "least", "opens"),
    [
        ([{"date": "2026-07-01", "close": 20.0}], 20.0, True),
        ([{"date": "2026-07-01", "close": 19.99}], 20.0, False),
        # today's own bar and an older one aren't the session before
        (
            [{"date": "2026-06-30", "close": 30.0}, {"date": "2026-07-02", "close": 30.0}],
            20.0,
            False,
        ),
        ([], 20.0, False),
        ([], 0.0, True),  # the rule off: VIX isn't read
    ],
)
def test_pairs_residual_opens_only_after_a_high_vix_close(broker, monkeypatch, vix, least, opens):
    """A stock far from its ETF opens only when VIX closed at RES_MIN_VIX or more the session
    before; one already held closes and its hedge goes whatever VIX says (R119)."""
    import pairs_stat_arb_algo as ps

    monkeypatch.setattr(ps, "PAIRS", [])
    monkeypatch.setattr(ps, "RES_UNIVERSE", {"AAA": "XLF", "BBB": "XLF"})
    monkeypatch.setattr(ps, "RES_MIN_VIX", least)
    monkeypatch.setattr(ps, "now_ny", lambda: datetime(2026, 7, 2, 15, 52, tzinfo=NY))
    stock, etf = _residual_market()
    broker.history.update(
        AAA=daily_bars(stock[:-1]), BBB=daily_bars(stock[:-1]), XLF=daily_bars(etf[:-1]), VIX=vix
    )
    back = stock[-1] * 1.01  # BBB is held and has reverted; AAA has just fallen
    assert ps.residual_side(1, ps.residual_sscore([*stock[:-1], back], etf)[0]) == 0
    for sym, px in (("AAA", stock[-1] * 0.97), ("BBB", back), ("XLF", etf[-1])):
        broker.quotes[sym] = {
            "symbol": sym,
            "bid": round(px - 0.01, 2),
            "ask": round(px + 0.01, 2),
            "last": px,
            "spread_pct": 0.0004,
        }

    async def run():
        algo = ps.PairsStatArbAlgo()
        algo.backend.http = broker.client()
        await algo._marketable_leg("BBB", "BUY", 10, gate_spread=False)
        await algo._marketable_leg("XLF", "SELL", 20, gate_spread=False)
        await algo._cycle()
        await algo.backend.aclose()

    asyncio.run(run())
    assert "BBB" not in broker.positions
    assert ("AAA" in broker.positions) is opens
    assert ("XLF" in broker.positions) is opens  # hedges AAA, or nothing is left to hedge
