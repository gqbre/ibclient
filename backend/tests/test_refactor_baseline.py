"""What the platform does today, written down, so a refactor that changes it fails here: every trade of
the intraday algos on three synthetic days, and the shape of every REST route and MCP tool.

A change that is meant to alter one of them rewrites the files, and the diff shows what changed:
``UPDATE_BASELINE=1 pytest backend/tests/test_refactor_baseline.py``."""

import asyncio
import json
import os
from pathlib import Path

import main
import mcp_server
from tests.test_algo_replay import DAYS, INTRADAY, day, replay  # noqa: F401  (``day``: the fixture)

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


def test_the_algos_still_make_the_same_trades(day, request):  # noqa: F811
    when, seed = request.node.callspec.params["day"]
    check(
        f"trades_{when}_{seed}",
        {
            algo: [
                {
                    "symbol": t["symbol"],
                    "side": t["side"],
                    "shares": t["shares"],
                    "entry": [t["entry_time"], round(t["entry_price"], 2)],
                    "exit": [t["exit_time"], round(t["exit_price"], 2), t["exit_type"]],
                    "fees": round(t["fees"], 2),
                }
                for t in replay(day, algo)["trades"]
            ]
            for algo in INTRADAY
        },
    )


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
