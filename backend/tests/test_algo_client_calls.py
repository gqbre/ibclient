"""Every call an algo, an agent or a script makes on the backend client fits the client's real signature.

The unit tests replace the client with fakes, which accept what they are given: on 2026-12-29 the news algo
asked for ``history()`` without its required ``use_rth``, so it could never buy, and every test passed."""

import ast
import inspect
from pathlib import Path

from utils import BackendClient

ROOT = Path(__file__).resolve().parents[2]
CLIENTS = {"backend", "self.backend", "algo.backend", "self.hand", "client"}


def sources():
    for folder in ("backend/algo", "backend/agents", "scripts"):
        yield from sorted((ROOT / folder).rglob("*.py"))


def calls():
    """(file:line, method, call) for each ``<client>.<a BackendClient method>(...)``."""
    for path in sources():
        if "private" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and ast.unparse(node.func.value) in CLIENTS
                and inspect.isfunction(vars(BackendClient).get(node.func.attr))
            ):
                yield f"{path.relative_to(ROOT)}:{node.lineno}", node.func.attr, node


def misfit(method: str, call: ast.Call) -> str | None:
    """Why ``call`` can't run, or None. A ``*args`` / ``**kwargs`` call may supply anything, so only
    what it names is checked."""
    unpacked = any(isinstance(a, ast.Starred) for a in call.args) or any(
        k.arg is None for k in call.keywords
    )
    args = [None for a in call.args if not isinstance(a, ast.Starred)]
    kwargs = {k.arg: None for k in call.keywords if k.arg}
    signature = inspect.signature(getattr(BackendClient, method))
    try:
        (signature.bind_partial if unpacked else signature.bind)(None, *args, **kwargs)
    except TypeError as e:
        return str(e)
    return None


def test_every_client_call_fits_the_clients_signature():
    found = list(calls())
    assert len(found) > 150, "the search found too few calls: has a client been renamed?"
    assert [
        f"{where} {method}: {why}" for where, method, call in found if (why := misfit(method, call))
    ] == []


def test_it_sees_the_call_that_started_this():
    bad = ast.parse('self.backend.history(symbol, "1 day", "2 M")').body[0].value
    good = ast.parse('self.backend.history(symbol, "1 day", "2 M", use_rth=True)').body[0].value
    assert "use_rth" in misfit("history", bad) and misfit("history", good) is None
