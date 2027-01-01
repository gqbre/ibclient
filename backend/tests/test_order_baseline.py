"""The orders of the parts ``test_refactor_baseline.py`` doesn't reach (the current order-flow, SOXL, top
trade rate and news rules, options, the agents), written down, so a refactor that changes one fails here.

Each case runs a scenario the part's own tests already have, and records every order it sends, in order. A change
meant to alter one rewrites the files: ``UPDATE_BASELINE=1 pytest backend/tests/test_order_baseline.py``."""

import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import pytest
from backtest.sim.server import SimBackend

from app.core import clock
from app.core.market_calendar import NY
from tests.agent_desk import test_agents_workflow, test_release_orders
from tests.scripts.test_algo_smoke_script import FakeIB, smoke  # noqa: F401  (fixtures)
from tests.strategies import (
    test_news_drift,
    test_ofi_turn,
    test_option_regime,
    test_soxl_after_fall,
    test_ttr_pullback_orders,
)
from tests.strategies.test_option_regime import desk  # noqa: F401  (fixture)
from tests.strategies.test_ttr_pullback_orders import fake  # noqa: F401  (fixture)

FOLDER = Path(__file__).parent / "baseline" / "orders"


def check(name: str, got: list[str]) -> None:
    assert got, f"{name}: no order was sent"
    path = FOLDER / f"{name}.json"
    if os.environ.get("UPDATE_BASELINE"):
        FOLDER.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(got, indent=1) + "\n")
    assert path.exists(), f"no baseline: run with UPDATE_BASELINE=1 to write {path.name}"
    assert got == json.loads(path.read_text()), f"{path.name} no longer matches"


def line(*parts) -> str:
    return " ".join(p if isinstance(p, str) else json.dumps(p, sort_keys=True, default=str) for p in parts)  # fmt: skip


@pytest.fixture
def sent(monkeypatch, broker):
    """Every order that reaches one of the three stand-ins for the broker."""
    orders: list[str] = []
    mock_class = type(broker)  # pytest's own copy of conftest, not ``tests.conftest``
    mock, sim = mock_class.handler, SimBackend.handle

    def of_mock(self, request):
        if request.method != "GET":
            body = json.loads(request.content or b"null") or dict(request.url.params)
            orders.append(line(request.method, request.url.path, body))
        return mock(self, request)

    async def of_sim(self, method, path, params, body, headers):
        if method != "GET":
            orders.append(line(method, path, body or params or {}))
        return await sim(self, method, path, params, body, headers)

    monkeypatch.setattr(mock_class, "handler", of_mock)
    monkeypatch.setattr(SimBackend, "handle", of_sim)
    for ib in (FakeIB, test_option_regime.BrokerIB):
        monkeypatch.setattr(ib, "placeOrder", placing(orders, ib.placeOrder))
        monkeypatch.setattr(ib, "cancelOrder", cancelling(orders, ib.cancelOrder))
    return orders


FIELDS = ("action", "orderType", "totalQuantity", "lmtPrice", "auxPrice", "tif", "outsideRth",
          "triggerPrice", "adjustedStopPrice", "adjustedOrderType", "ocaType", "orderRef")  # fmt: skip
UNSET = re.compile(r"^(1\.79\d*e\+308|2147483647|170141183460469231731687303715884105727)$")


def placing(orders, place):
    def placed(self, contract, order):
        legs = [f"{leg.action} {leg.ratio}" for leg in getattr(contract, "comboLegs", None) or []]
        values = {f: str(getattr(order, f, "")) for f in FIELDS}
        orders.append(
            line(
                "place",
                contract.symbol,
                contract.secType,
                legs,
                {k: v for k, v in values.items() if v not in ("", "None") and not UNSET.match(v)},
            )
        )
        return place(self, contract, order)

    return placed


def cancelling(orders, cancel):
    def cancelled(self, order):
        orders.append(line("cancel", order.action, order.orderType))
        return cancel(self, order)

    return cancelled


@pytest.mark.parametrize("scenario", ["test_a_long_from_its_entry_to_the_close", "test_a_short_is_its_mirror_image"])  # fmt: skip
def test_order_flow_turn_day(broker, monkeypatch, sent, scenario):
    getattr(test_ofi_turn, scenario)(test_ofi_turn.Desk(broker, monkeypatch))
    check(f"ofi_{'short' if 'short' in scenario else 'long'}", sent)


def test_soxl_after_a_fall(tmp_path_factory, sent):
    test_soxl_after_fall.replay(tmp_path_factory, 3)
    check("soxl_after_fall", sent)


def test_top_trade_rate_pullback(fake, sent):  # noqa: F811
    test_ttr_pullback_orders.test_buy_restart_after_the_stop_became_a_trail_then_close(fake)
    check("ttr_pullback", sent)


def test_news_drift_rule(monkeypatch, sent):
    drift = test_news_drift.Desk(monkeypatch)
    test_news_drift.test_sold_at_1555_on_the_third_session_after_and_not_before(drift)
    backend = drift.backend
    check("news_drift", [line("entry", *e) for e in backend.entries]
          + [line("protect", *p) for p in backend.protected]
          + [line("cancel", c) for c in backend.cancelled]
          + [line("close", *c) for c in backend.closes])  # fmt: skip


@pytest.fixture
def morning():
    """The clock from 2026-12-30 11:00 New York on: an option's limit price depends on the hours left to
    its expiry. Asked for before ``desk``, which picks the expiries from today."""
    offset = datetime(2026, 12, 30, 11, 0, tzinfo=NY).timestamp() - time.time()
    clock.use(lambda: time.time() + offset)
    yield
    clock.use(None)


def test_options_entry_and_profit_close(morning, desk, sent):  # noqa: F811
    test_option_regime.test_profit_target_closes_with_reversed_legs(desk)
    check("option_regime", sent)


def test_release_reader(tmp_path, monkeypatch, sent):
    log = test_release_orders.log.__wrapped__(
        monkeypatch
    )  # that module's own fixture, which it reads
    test_release_orders.test_before_the_open_to_the_close(tmp_path, log)
    check("release_reader", sent)


def test_agent_desk(tmp_path, sent):
    test_agents_workflow.test_news_to_a_position_that_its_stop_closes_days_later(tmp_path)
    check("agent_desk", sent)
