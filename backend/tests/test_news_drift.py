"""NEWS_RULE=drift (research R135 / R137): results or guidance the stock answers with a rise is bought 15 minutes
later, with a GTC stop at the broker, and sold on the third session after."""

import asyncio
from datetime import datetime, timedelta

import news_sentiment_algo as ns
import pytest

from utils import BackendClient
from utils.market_hours import NY

DAYS = [datetime(2026, 7, d, tzinfo=NY) for d in (6, 7, 8, 9, 10, 13)]  # Mon..Fri, Mon
TODAY = DAYS[2]


class Backend:
    """What the drift rule asks of the backend."""

    def __init__(self):
        self.day = TODAY
        self.orders_in_progress = 0
        self.items: list[dict] = []
        self.prices = {"ACME": 104.0, "SPY": 500.0}
        self.volume = 1_000_000
        self.held: dict[str, int] = {}  # this algo's
        self.account: dict[str, int] = {}
        self.entries: list[tuple] = []
        self.closes: list[tuple] = []
        self.protected: list[tuple] = []

    async def news_feed(self, since=0, symbols=None, limit=200):
        new = [i for i in self.items if i["seq"] > since]
        return {"items": new[:limit], "seq": max([since, *(i["seq"] for i in new)])}

    async def history(self, symbol, bar_size, duration, **kwargs):
        close = 500.0 if symbol == "SPY" else 100.0
        if bar_size == "1 min":
            return [{"date": f"{self.day.date()} 09:59:00-04:00", "close": close}]
        days, day = [], self.day
        while len(days) < 30:
            day -= timedelta(days=1)
            if day.weekday() < 5:
                days.append(day)
        return [
            {"date": d.date().isoformat(), "high": close * 1.01, "low": close * 0.99, "close": close,
             "volume": self.volume}
            for d in reversed(days)
        ]  # fmt: skip

    async def contract_info(self, symbol):
        return {"longName": "ACME CORP"}

    async def price(self, symbol):
        return self.prices.get(symbol)

    async def quote(self, symbol):
        p = self.prices[symbol]
        return {"bid": p - 0.01, "ask": p + 0.01, "spread_pct": 0.0002}

    async def market_data_live(self):
        return True

    async def size_today(self):
        return 1.0

    async def positions_or_none(self):
        return {s: {"position": n} for s, n in self.account.items() if n}

    async def owned_positions(self):
        return {
            s: {"position": n, "avgCost": 104.0, "marketPrice": self.prices[s]}
            for s, n in self.held.items()
            if n
        }

    owned_positions_answered = owned_positions

    async def fill_limit(self, symbol, action, shares, limit, **flags):
        self.entries.append(
            (symbol, action, shares, limit, flags["outside_rth"], flags["exchange"])
        )
        self.held[symbol] = self.account[symbol] = shares
        return {"filled": shares, "avgFillPrice": limit}

    async def open_orders(self):
        return []

    async def adopt_exit_order(self, symbol, orders):
        return None

    async def protect(self, symbol, shares, level, action="SELL", **kwargs):
        self.protected.append((symbol, shares, level, kwargs))
        return "stop"

    async def stop_failed(self, symbol, side, level, price):
        return price < level

    async def exited(self, symbol, shares, *ids):
        return False

    async def close_symbol(self, symbol, shares=None):
        self.closes.append((symbol, shares))
        self.held[symbol] = self.account[symbol] = 0
        return True

    async def executions(self):
        return []


class Desk:
    def __init__(self, monkeypatch):
        self.backend, self.now = Backend(), TODAY.replace(hour=10)
        monkeypatch.setattr(ns, "SYMBOLS", ["ACME"])
        monkeypatch.setattr(ns, "EXCLUDE", {"JPM"})
        monkeypatch.setattr(ns, "now_ny", lambda: self.now)
        self.algo = self.start()

    def start(self):
        algo = ns.DriftNewsAlgo()
        algo.backend = self.backend
        asyncio.run(algo._reconcile())
        return algo

    def news(
        self,
        title="ACME CORP: financial results",
        source="SEC 8-K",
        kind="earnings",
        symbol="ACME",
        at=None,
    ):
        seq = len(self.backend.items) + 1
        at = at or TODAY.replace(hour=7)
        self.backend.items.append(
            {"seq": seq, "symbol": symbol, "source": source, "kind": kind, "title": title,
             "time": at.isoformat(), "same_as": None}
        )  # fmt: skip

    def at(self, hour, minute, day=TODAY):
        self.now = self.backend.day = day
        self.now = day.replace(hour=hour, minute=minute)
        self.algo._polled = self.algo._reread = float("-inf")
        asyncio.run(self.algo._cycle())
        return self.algo.active.get("ACME")


@pytest.fixture
def desk(monkeypatch):
    return Desk(monkeypatch)


def stop_of(limit):
    return round(limit * 0.9, 2)


def test_a_purchase_outside_hours_gets_a_stop_that_works_there(desk):
    desk.news(at=TODAY.replace(hour=4))
    assert desk.at(4, 14) is None
    pos = desk.at(4, 15)
    assert pos and pos["shares"] == int(1000 // round(104.01 * 1.001, 2))
    ((_, action, _, limit, outside, _),) = desk.backend.entries
    assert (action, outside) == ("BUY", True)
    ((_, _, level, kwargs),) = desk.backend.protected
    assert level == stop_of(limit)
    assert kwargs == {"tif": "GTC", "limit_price": round(level * 0.98, 2), "outside_rth": True}


@pytest.mark.parametrize(
    ("hour", "outside"), [(8, True), (11, False), (17, True), (22, True), (2, True)]
)
def test_news_is_bought_fifteen_minutes_later_in_every_session(desk, hour, outside):
    desk.news(at=TODAY.replace(hour=hour))
    assert desk.at(hour, 14) is None
    assert desk.at(hour, 15)
    assert desk.backend.entries[0][4] is outside


def test_news_on_a_shut_market_waits_for_it_to_open():
    saturday = datetime(2026, 7, 11, 12, 0, tzinfo=NY)
    due = ns.first_open(saturday)
    assert ns.market_session(due) != "CLOSED" and due.date() == datetime(2026, 7, 12).date()
    assert ns.first_open(TODAY.replace(hour=2)) == TODAY.replace(hour=2)


def test_a_purchase_in_the_evening_belongs_to_the_next_day(desk):
    desk.news(at=TODAY.replace(hour=22))
    assert desk.at(22, 15)["day"] == DAYS[3].date().isoformat()


def test_overnight_the_price_is_watched_where_no_broker_stop_works(desk):
    desk.news(at=TODAY.replace(hour=22))
    desk.at(22, 15)
    desk.backend.prices["ACME"] = 80.0
    desk.at(23, 0)
    assert desk.backend.closes == [("ACME", 9)]


def test_no_stop_is_put_beside_a_resting_sale(desk):
    desk.news(at=TODAY.replace(hour=17))
    desk.at(17, 15)
    desk.backend.protected.clear()

    async def resting():
        return [{"symbol": "ACME", "action": "SELL", "orderType": "LMT", "orderRef": ns.ORDER_REF}]

    desk.backend.open_orders = resting
    desk.algo._protected = float("-inf")
    desk.at(17, 30)
    assert desk.backend.protected == []


def test_sold_at_1555_on_the_third_session_after_and_not_before(desk):
    desk.news(at=TODAY.replace(hour=10))
    desk.at(10, 15)
    for day in DAYS[3:5]:
        assert desk.at(15, 56, day)
    assert desk.at(15, 54, DAYS[5])
    desk.at(15, 55, DAYS[5])
    assert desk.backend.closes == [("ACME", 9)]


def test_a_restart_keeps_the_position_its_day_and_its_stop(desk):
    desk.news(at=TODAY.replace(hour=10))
    desk.at(10, 15)
    desk.backend.protected.clear()
    desk.algo = desk.start()
    pos = desk.algo.active["ACME"]
    assert pos["day"] == TODAY.date().isoformat()
    assert [p[:3] for p in desk.backend.protected] == [("ACME", 9, pos["stop"])]


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.backend.prices.update(ACME=100.2),  # the market shrugged
        lambda d: d.backend.prices.update(ACME=96.0),  # it fell: long only
        lambda d: d.backend.account.update(ACME=5),  # someone holds it
        lambda d: setattr(d.backend, "volume", 1000),  # too thin
    ],
)
def test_not_bought(desk, change):
    desk.news(at=TODAY.replace(hour=10))
    change(desk)
    assert desk.at(10, 15) is None and not desk.backend.entries


def test_which_news_counts(desk):
    desk.news(kind="management change")
    desk.news(title="Somebody else reports results", source="DJ-N")  # names another company
    desk.news(symbol="JPM")  # another algo's
    desk.news(at=DAYS[0].replace(hour=17))  # two sessions old
    assert desk.at(9, 45) is None and not desk.backend.entries
    desk.news(
        title="ACME raises guidance", source="DJ-N", kind="guidance", at=TODAY.replace(hour=10)
    )
    assert desk.at(10, 15) and len(desk.backend.entries) == 1


def test_news_seen_too_late_is_not_bought_and_nothing_twice(desk):
    desk.news()
    assert desk.at(10, 0) is None
    desk.news(at=TODAY.replace(hour=11))
    desk.at(11, 15)
    desk.at(11, 16)
    assert len(desk.backend.entries) <= 1


def test_the_switch_and_the_paper_settings(monkeypatch):
    from app.services import algo_service

    monkeypatch.setattr(ns, "RULE", "drift")
    assert isinstance(ns.make_algo(), ns.DriftNewsAlgo)
    env = next(a for a in algo_service.ALGOS if a["key"] == "news_sentiment")["run_env"]
    assert (
        env["NEWS_RULE"] == "drift"
        and "SOXL" in env["NEWS_EXCLUDE"]
        and "JPM" not in env["NEWS_EXCLUDE"]
    )
    assert "news_sentiment" not in algo_service.NO_BROKER_STOPS


def test_the_client_reads_the_feed(broker):
    client = BackendClient(log=print, owner="news_sentiment")
    asked = []

    async def get(path, params=None):
        asked.append((path, params))
        return {"success": True, "data": {"items": [], "seq": 3}}

    client.get = get
    assert asyncio.run(client.news_feed(since=2, symbols=["A", "B"], limit=5)) == {
        "items": [],
        "seq": 3,
    }
    assert asked == [("/news/feed", {"since": 2, "symbols": "A,B", "limit": 5})]
