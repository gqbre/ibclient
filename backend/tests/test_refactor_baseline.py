"""What the platform does today, written down, so a refactor that changes it fails here: every trade of
the intraday algos on three synthetic days and of the daily ones over five synthetic weeks, and the shape of every REST route and MCP tool.

A change that is meant to alter one of them rewrites the files, and the diff shows what changed:
``UPDATE_BASELINE=1 pytest backend/tests/test_refactor_baseline.py``.

Each replay also records every order request the algo sends (path and body, in order): a marketable
limit fills at the same price whatever its limit, so the trades alone miss a changed order."""

import asyncio
import json
import os
from datetime import date, time
from pathlib import Path

import pytest
from backtest.bars import DataStore
from backtest.sim import runner
from backtest.sim.server import SimBackend
from backtest.sources import fetch

import main
import mcp_server
from tests.algo_shared.test_algo_replay import DAYS, INTRADAY, day, replay  # noqa: F401  (``day``: the fixture)

FOLDER = Path(__file__).parent / "baseline"


def check(name: str, got) -> None:
    path = FOLDER / f"{name}.json"
    text = json.dumps(got, indent=1, sort_keys=True) + "\n"
    if os.environ.get("UPDATE_BASELINE"):
        FOLDER.mkdir(exist_ok=True)
        path.write_text(text)
    assert path.exists(), f"no baseline: run with UPDATE_BASELINE=1 to write {path.name}"
    assert got == json.loads(path.read_text()), (
        f"{path.name} no longer matches (see the module's text)"
    )


@pytest.fixture
def sent(monkeypatch):
    """Every order request (POST / DELETE) of the replays in a test, as sent."""
    requests, handle = [], SimBackend.handle

    async def recording(self, method, path, params, body, headers):
        if method != "GET":
            requests.append([method, path, body or params or {}])
        return await handle(self, method, path, params, body, headers)

    monkeypatch.setattr(SimBackend, "handle", recording)
    return requests


def run(sent, replaying) -> dict:
    del sent[:]
    r = replaying()
    assert r["error"] is None, r["error"]
    orders = [" ".join([m, p, json.dumps(b, sort_keys=True)]) for m, p, b in sent]
    return {"trades": [trade(t) for t in r["trades"]], "requests": orders, "open": r["open"]}


def trade(t: dict) -> dict:
    return {
        "symbol": t["symbol"],
        "side": t["side"],
        "shares": t["shares"],
        "entry": [t["entry_time"], round(t["entry_price"], 2)],
        "exit": [t["exit_time"], round(t["exit_price"], 2), t["exit_type"]],
        "fees": round(t["fees"], 2),
    }


def test_the_algos_still_make_the_same_trades(day, request, sent):  # noqa: F811
    when, seed = request.node.callspec.params["day"]
    check(
        f"trades_{when}_{seed}",
        {
            algo: {
                k: v
                for k, v in run(sent, lambda algo=algo: replay(day, algo)).items()
                if k != "open"
            }
            for algo in INTRADAY
        },
    )


STOCKS = ["AAA", "BBB", "CCC", "DDD"]
# Only as much changed as made-up prices need for each daily algo to trade within the five weeks
DAILY = {
    "etf_dual_momentum": {},
    "rsi_pullback": {"SYMBOLS": [*STOCKS, "SPY", "QQQ"], "ENTRY_RSI": 40.0},
    "pairs_stat_arb": {
        "PAIRS": [("XLK", "QQQ"), ("EWA", "EWC")],
        "ENTRY_Z": 1.0,
        "RES_UNIVERSE": dict.fromkeys(STOCKS, "XLK"),
        "RES_ENTRY_S": 0.5,
        "RES_MIN_VIX": 0.0,
    },
    "month_end_treasury": {},
    "low_close_rebound": {"SYMBOLS": STOCKS, "PLACES": 2, "VIX_MIN": 0.0, "LOW_PART": 0.6},
}


@pytest.fixture(scope="module")
def weeks(tmp_path_factory):
    """25 sessions of made-up prices with a month end inside, and a year of daily bars before."""
    store = DataStore(str(tmp_path_factory.mktemp("daily") / "gen"))
    names = [*STOCKS, "SPY", "EFA", "IEF", "BIL", "XLK", "QQQ", "EWA", "EWC", "VGIT", "VIX"]
    fetch.generate(store, names, 25, date(2026, 11, 13), seed=7, say=lambda _: None)
    return store


@pytest.mark.parametrize("algo", DAILY)
def test_the_daily_algos_still_make_the_same_trades(weeks, algo, sent):
    days = weeks.days()
    (label, start, end) = runner.windows(
        weeks, days[0], days[-1], (time(9, 25), time(16, 5)), True
    )[0]
    task = {"algo": algo, "data_dir": weeks.root, "label": label, "start": start, "end": end}
    got = run(sent, lambda: runner.run_window(task | {"overrides": DAILY[algo]}))
    assert got["trades"], f"{algo} traded on these weeks before and no longer does"
    got["held"] = sorted([t["symbol"], t["side"], t["shares"]] for t in got.pop("open"))
    check(f"daily_{algo}", got)


def fields(schema: dict, parts: dict) -> dict:
    """Field name -> required, of a request body."""
    if "$ref" in schema:
        schema = parts[schema["$ref"].rsplit("/", 1)[1]]
    required = set(schema.get("required", []))
    return {name: name in required for name in schema.get("properties", {})}


def test_the_rest_api_keeps_its_routes_and_inputs():
    spec = main.app.openapi()
    parts = spec.get("components", {}).get("schemas", {})
    routes = {}
    for path, operations in spec["paths"].items():
        for method, op in operations.items():
            body = op.get("requestBody", {}).get("content", {}).get("application/json", {})
            routes[f"{method.upper()} {path}"] = {
                "params": {p["name"]: p.get("required", False) for p in op.get("parameters", [])},
                "body": fields(body.get("schema", {}), parts) if body else {},
            }
    check("rest_api", routes)


def test_the_mcp_server_keeps_its_tools_and_inputs():
    tools = asyncio.run(mcp_server.mcp.list_tools())
    check(
        "mcp_tools",
        {
            t.name: {
                name: name in t.input_schema.get("required", [])
                for name in t.input_schema.get("properties", {})
            }
            for t in tools
        },
    )
