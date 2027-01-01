"""Option trades on the paper scorecard: a spread is one trade, paired by contract, times its multiplier."""

import pytest
from backtest.performance import scorecard
from backtest.performance.reconcile import round_trips

REF = "algo:option_regime"
LOW, HIGH = "IWM   270205P00267500", "IWM   270205P00272000"


def fill(n, day, side, local, price, order, fee=0.8, **more):
    return {"execId": str(n), "time": f"{day}T19:29:11+00:00", "symbol": "IWM", "secType": "OPT",
            "localSymbol": local, "side": side, "shares": 1.0, "price": price, "orderId": order,
            "permId": order, "orderRef": REF, "commission": fee, "liquidity": "add", **more}  # fmt: skip


def combo(n, day, side, price, order):
    """IB's summary row of the combo order: no commission of its own."""
    return fill(
        n, day, side, "IWM", price, order, secType="BAG", commission=None, localSymbol="IWM"
    )


OPENED = [
    combo(1, "2026-12-28", "BOT", 2.27, 1),
    fill(2, "2026-12-28", "BOT", HIGH, 7.23, 1),
    fill(3, "2026-12-28", "SLD", LOW, 4.96, 1),
]
CLOSED = [
    combo(4, "2026-12-31", "BOT", -3.33, 2),
    fill(5, "2026-12-31", "SLD", HIGH, 12.88, 2, fee=1.0),
    fill(6, "2026-12-31", "BOT", LOW, 9.55, 2, fee=1.0),
]


def test_a_spread_is_one_trade():
    (trade,), still_open = round_trips(OPENED + CLOSED, REF)
    assert still_open == []
    assert (trade["symbol"], trade["side"], trade["shares"]) == ("IWM", "long", 1)
    assert (trade["entry_price"], trade["exit_price"]) == (2.27, 3.33)  # the net premium
    assert trade["fees"] == pytest.approx(3.6)
    assert trade["pnl"] == pytest.approx((3.33 - 2.27) * 100 - 3.6)
    assert trade["pnl"] == trade["pnl_fixed"] == trade["pnl_tiered"]  # as charged


def test_a_credit_spread_is_short_and_its_open_legs_are_named_by_contract():
    credit = [
        fill(2, "2026-12-28", "SLD", HIGH, 7.23, 1),
        fill(3, "2026-12-28", "BOT", LOW, 4.96, 1),
    ]
    back = [
        fill(5, "2026-12-31", "BOT", HIGH, 6.00, 2),
        fill(6, "2026-12-31", "SLD", LOW, 4.50, 2),
    ]
    (trade,), _ = round_trips(credit + back, REF)
    assert (trade["side"], trade["entry_price"], trade["exit_price"]) == ("short", 2.27, 1.5)
    assert trade["pnl"] == pytest.approx(77 - 3.2)
    closed, legs = round_trips(credit, REF)
    assert closed == [] and {x["symbol"] for x in legs} == {" ".join(HIGH.split()), " ".join(LOW.split())}  # fmt: skip


def test_the_scorecard_and_calendar_show_it_and_ask_for_no_commission(tmp_path):
    for rows in (OPENED, CLOSED):
        scorecard.save(str(tmp_path), rows)
    row = next(
        r for r in scorecard.build(str(tmp_path), "2026-12-31") if r["algo"] == "option_regime"
    )
    assert (row["trades"], row["net"], row["fees"]) == (1, 102.4, 3.6)
    assert row["no_commission"] == 0 and row["open"] == []
    (day,) = [d for d in scorecard.calendar(str(tmp_path)) if d["day"] == "2026-12-31"]
    assert (day["trades"], day["net"]) == (1, 102.4)
    # an open option leg is not priced off a stock position of the same name
    open_legs = round_trips(OPENED, REF)[1]
    assert scorecard.open_results(open_legs, {"IWM": [100.0, 250.0]}) == (0, 0.0)


def units(n, rows, shares):
    return [r | {"execId": f"{r['execId']}-{n}", "shares": shares} for r in rows]


def test_a_spread_closed_in_parts_is_one_trade_once_it_is_all_closed():
    opened = units(1, OPENED, 2.0)
    first = units(2, CLOSED, 1.0)
    rest = [r | {"orderId": 3, "permId": 3, "time": "2027-01-04T15:00:00+00:00"} for r in units(3, CLOSED, 1.0)]  # fmt: skip
    closed, still_open = round_trips(opened + first, REF)
    assert closed == [] and [x["shares"] for x in still_open] == [1, 1]
    (trade,), still_open = round_trips(opened + first + rest, REF)
    assert still_open == [] and trade["exit_time"] == "2027-01-04T15:00:00+00:00"
    assert (trade["shares"], trade["entry_price"], trade["exit_price"]) == (2, 2.27, 3.33)


def test_one_leg_closed_alone_is_not_yet_a_trade():
    closed, still_open = round_trips(OPENED + CLOSED[:2], REF)
    assert closed == [] and [x["symbol"] for x in still_open] == [" ".join(LOW.split())]


def test_ratio_legs_are_counted_in_units():
    opened = [fill(2, "2026-12-28", "BOT", HIGH, 7.00, 1), fill(3, "2026-12-28", "SLD", LOW, 3.00, 1, shares=2.0)]  # fmt: skip
    back = [fill(5, "2026-12-31", "SLD", HIGH, 9.00, 2), fill(6, "2026-12-31", "BOT", LOW, 3.50, 2, shares=2.0)]  # fmt: skip
    (trade,), _ = round_trips(opened + back, REF)
    assert (trade["shares"], trade["side"], trade["entry_price"], trade["exit_price"]) == (
        1,
        "long",
        1.0,
        2.0,
    )


def test_a_missing_option_commission_is_estimated_at_fixed():
    rows = [r | {"commission": None} for r in OPENED + CLOSED]
    (trade,), _ = round_trips(rows, REF)
    assert (trade["fees"], trade["fees_fixed"]) == (0, 2.6)
