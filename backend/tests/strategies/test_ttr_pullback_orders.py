"""The pullback rule's orders through the real backend on a fake IB: the entry with its adjustable
stop, a restart after IB turned that stop into a trail (reported as FIX PEGGED), and the close."""

import asyncio
import time

import httpx
import pytest
import top_trade_rate_algo as ttr

import main
from app.core import clock
from tests.scripts.test_algo_smoke_script import MORNING, smoke  # noqa: F401  (the fake IB's fixture)
from utils import BackendClient, pullback
from utils.day_state import DayState


def algo():
    ranker = ttr.TopTradeRateAlgo()
    ranker.backend = BackendClient(lambda line: None, owner="top_trade_rate")
    ranker.backend.http = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app), base_url="http://test"
    )
    ranker.pullback_state = DayState("top_trade_rate")
    return pullback.PullbackAlgo(ranker, lambda line: None)


def working(ib):
    return [t for t in ib.openTrades() if t.order.action == "SELL"]


@pytest.fixture
def fake(smoke):  # noqa: F811
    """(run a coroutine in market hours, the fake IB): the smoke fixture's."""
    ib = next(c.cell_contents for c in smoke.__closure__ if hasattr(c.cell_contents, "placeOrder"))

    def run(coroutine):
        started = time.monotonic()
        clock.use(lambda: MORNING + time.monotonic() - started)
        return asyncio.run(coroutine)

    return run, ib


def test_buy_restart_after_the_stop_became_a_trail_then_close(fake):
    run, ib = fake

    async def go():
        first = algo()
        first._new_day()
        await first._buy("XYZ", adr=4.0, vwap=99.0)
        pos = first.active["XYZ"]
        (stop,) = working(ib)
        assert (stop.order.orderType, float(stop.order.auxPrice)) == (
            "STP",
            pytest.approx(pos.stop_price),
        )
        assert float(stop.order.triggerPrice) == pytest.approx(pos.trigger)
        assert float(stop.order.adjustedStopPrice) == pytest.approx(pos.floor)
        assert float(stop.order.totalQuantity) == pos.shares == ib.held

        # IB converts it
        stop.order.orderType, ib.price = "FIX PEGGED", 105.0
        second = algo()
        await second._reconcile()
        adopted = second.active["XYZ"]
        assert working(ib) == [stop], "no second stop beside the trail"
        assert (adopted.stop_id, adopted.native) == (stop.order.orderId, True)
        assert await second.restore_stops({"XYZ": ib.held}) and working(ib) == [stop]

        await second.flatten_owned()
        assert ib.held == 0 and working(ib) == [] and second.active == {}

    run(go())


def test_the_trail_is_not_taken_as_armed_before_ibs_trigger():
    pos = pullback.Position("XYZ", 10, 100.0, 4.0, 96.1, None, trigger=104.1, floor=100.1)
    pos.best = 104.05  # a range over the fill, not yet at IB's trigger
    assert pos.level() == 96.1
    pos.best = 104.2
    assert pos.level() == pytest.approx(100.2)
