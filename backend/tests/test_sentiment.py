"""FinBERT headline scores: the sum made of the model's output, and that the news algo only records them."""

import asyncio

import news_sentiment_algo as algo
import pytest

from utils import second_look, sentiment


def test_net_goes_by_the_models_label_names():
    labels = {0: "positive", 1: "negative", 2: "neutral"}
    assert sentiment.net([0.7, 0.1, 0.2], labels) == 0.6
    assert sentiment.net([0.1, 0.7, 0.2], {0: "negative", 1: "neutral", 2: "Positive"}) == 0.1


class Fake:
    def __init__(self, fails=False):
        self.fails, self.seen = fails, []

    def score(self, headlines):
        if self.fails:
            raise RuntimeError("no model")
        self.seen += headlines
        return [0.93] * len(headlines)


@pytest.mark.parametrize("fails", [False, True])
def test_the_algo_records_the_score_and_nothing_more(monkeypatch, fails):
    lines = []
    monkeypatch.setattr(algo, "log", lines.append)
    holder = algo.NewsSentimentAlgo.__new__(algo.NewsSentimentAlgo)
    holder.finbert = Fake(fails)
    assert holder._shadow_score("AAPL", "Apple beats estimates") is None
    expected = "error: FinBERT: RuntimeError" if fails else "[AAPL] finbert +0.93 (words +2)"
    assert lines[0].startswith(expected)


def test_off_by_default_and_a_missing_model_never_stops_the_algo(monkeypatch):
    assert algo.load_finbert() is None
    lines = []
    monkeypatch.setattr(algo, "log", lines.append)
    monkeypatch.setattr(algo, "FINBERT", True)

    def missing():
        raise ImportError("torch")

    monkeypatch.setattr(sentiment, "FinBert", missing)
    assert algo.load_finbert() is None and "unavailable" in lines[0]


@pytest.mark.parametrize(
    "tone, fails, score", [(0.93, False, 4), (0.3, False, 0), (0.93, True, 0), (None, False, 0)]
)
def test_the_quick_rule_buys_only_what_finbert_agrees_with(monkeypatch, tone, fails, score):
    monkeypatch.setattr(algo, "REQUIRE_FINBERT", True)
    monkeypatch.setattr(algo, "log", lambda _line: None)
    holder = algo.QuickNewsAlgo.__new__(algo.QuickNewsAlgo)
    holder.facts = {"AAPL": (["apple"], False)}
    holder.doubted, holder.agreed, holder.second_look = {}, set(), None
    holder.finbert = None if tone is None else Fake(fails)
    if holder.finbert is not None:
        holder.finbert.score = lambda h: Fake(fails).score(h) and [tone]
    assert holder._score("AAPL", "Apple raises guidance")[0] == score
    assert holder._score("AAPL", "Apple cuts guidance")[0] <= -2  # bad news stays the word list's
    monkeypatch.setattr(algo, "REQUIRE_FINBERT", False)
    assert holder._score("AAPL", "Apple raises guidance")[0] == 4


def test_a_long_round_of_headlines_still_watches_the_positions(monkeypatch):
    monkeypatch.setattr(algo, "SYMBOLS", [f"S{i}" for i in range(60)])
    monkeypatch.setattr(algo, "market_session", lambda _now: "RTH")
    looks = []

    class Backend:
        async def positions_or_none(self):
            return {}

    async def monitor():
        looks.append(len(polled))

    async def poll(symbol):
        polled.append(symbol)
        return 0

    polled: list[str] = []
    holder = algo.NewsSentimentAlgo.__new__(algo.NewsSentimentAlgo)
    holder.backend, holder.active, holder._last_news_poll = Backend(), {}, None
    holder._monitor, holder._poll_symbol_news = monitor, poll
    asyncio.run(holder._cycle())
    assert looks == [0, 25, 50]


class Reply:
    def __init__(self, text='{"verdict": "buy", "reason": "raised"}', stop="end_turn", fails=False):
        self.text, self.stop, self.fails, self.asked = text, stop, fails, []

    async def create(self, run_id, **request):
        self.asked.append(request)
        if self.fails:
            raise RuntimeError("daily cap")
        return {"stop_reason": self.stop, "content": [{"type": "text", "text": self.text}]}


@pytest.mark.parametrize(
    "reply, buy",
    [
        (Reply(), True),
        (Reply('{"verdict": "skip", "reason": "old"}'), False),
        (Reply("no"), False),
        (Reply(stop="refusal"), False),
        (Reply(fails=True), False),
    ],
)
def test_claude_is_asked_and_anything_but_a_clear_buy_is_a_skip(monkeypatch, tmp_path, reply, buy):
    monkeypatch.setattr(second_look, "DIR", tmp_path)
    look = second_look.SecondLook(claude=reply)
    got = asyncio.run(look.ask("AAPL", "apple", "Apple raises guidance", -0.01, 101.0, 100.0, 99.0))
    assert got[0] is buy
    question = reply.asked[0]["messages"][0]["content"]
    assert "+1.00%" in question and "+2.02%" in question


@pytest.mark.parametrize(
    "mode, asked", [("paper_trading", True), ("live_trading", False), (None, False)]
)
def test_claude_decides_on_paper_accounts_only(monkeypatch, mode, asked):
    monkeypatch.setattr(algo, "log", lambda _line: None)
    calls = []

    class Backend:
        async def get(self, _path):
            return {"mode": mode}

        async def history(self, *_args):
            return []

        async def price(self, _symbol):
            return 100.0

    class Look:
        async def ask(self, *args):
            calls.append(args)
            return True, "yes"

    holder = algo.QuickNewsAlgo.__new__(algo.QuickNewsAlgo)
    holder.backend, holder.second_look, holder.read_at = Backend(), Look(), {}
    holder.facts, holder.doubted = (
        {"AAPL": (["apple"], False)},
        {"AAPL": ("Apple raises guidance", 0.1)},
    )
    assert asyncio.run(holder._claude_buys("AAPL")) is asked and bool(calls) is asked


def test_a_doubted_headline_waits_for_claude_only_where_there_is_one(monkeypatch):
    monkeypatch.setattr(algo, "REQUIRE_FINBERT", True)
    monkeypatch.setattr(algo, "log", lambda _line: None)
    holder = algo.QuickNewsAlgo.__new__(algo.QuickNewsAlgo)
    holder.facts, holder.doubted, holder.agreed = {"AAPL": (["apple"], False)}, {}, set()
    holder.finbert, holder.second_look = Fake(), object()
    holder.finbert.score = lambda _h: [0.1]
    assert holder._score("AAPL", "Apple raises guidance")[0] == 4 and "AAPL" in holder.doubted
    holder.second_look, holder.doubted = None, {}
    assert holder._score("AAPL", "Apple raises guidance")[0] == 0 and not holder.doubted
