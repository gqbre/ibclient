"""scripts/private_check.sh: private algos (their own repository) checked against this checkout."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from app.core import algo_versions

ROOT = Path(__file__).resolve().parents[3]

ALGO = """import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import OwnershipLedger

SHARES = 3


def ledger() -> OwnershipLedger:
    return OwnershipLedger("my_edge")
"""

# passes only when the public fixtures moved the ledgers out of the real folder
TEST = """import os

import my_edge_algo


def test_the_ledger_is_not_the_real_one():
    assert not my_edge_algo.ledger().path.startswith(os.environ["REAL_LOGS"])
"""


def check(folder) -> subprocess.CompletedProcess:
    env = {**os.environ, "PRIVATE_ALGOS": str(folder)}
    env["REAL_LOGS"] = str(ROOT / "backend" / "algo" / "logs") + os.sep
    env.pop("COVERAGE_PROCESS_START", None)
    return subprocess.run(
        ["bash", str(ROOT / "scripts" / "private_check.sh")],
        env=env,
        capture_output=True,
        text=True,
    )


def private(folder: Path, script: str = ALGO) -> Path:
    (folder / "tests").mkdir()
    (folder / "my_edge_algo.py").write_text(script)
    (folder / "tests" / "test_edge.py").write_text(TEST)
    (folder / "registry.json").write_text(
        json.dumps([{"key": "my_edge", "script": "my_edge_algo.py"}])
    )
    return folder


def test_without_private_algos_it_does_nothing(tmp_path):
    got = check(tmp_path)
    assert got.returncode == 0 and got.stdout.strip() == "no private algos"


def test_their_tests_run_with_the_public_fixtures(tmp_path):
    got = check(private(tmp_path))
    assert got.returncode == 0, got.stdout + got.stderr
    assert "1 passed" in got.stdout and "tests passed" in got.stdout.splitlines()[-1]


def test_a_broken_script_or_registry_fails(tmp_path):
    private(tmp_path, ALGO + "\nprint(undefined_name)\n")
    assert check(tmp_path).returncode == 1
    (tmp_path / "my_edge_algo.py").write_text(ALGO)
    (tmp_path / "registry.json").write_text(json.dumps([{"key": "gone", "script": "gone_algo.py"}]))
    got = check(tmp_path)
    assert got.returncode == 1 and "no script for ['gone']" in got.stderr


@pytest.mark.parametrize(
    ("history", "says"),
    [
        ([["2027-01-05"]], 'is not ["YYYY-MM-DD"'),
        ([["2027-1-5", "first"]], "not a YYYY-MM-DD date"),
        ([["2027-02-01", "second"], ["2027-01-05", "first"]], "oldest first"),
        ("2027-01-05", "not a list"),
    ],
)
def test_a_malformed_version_history_fails(tmp_path, history, says):
    private(tmp_path)
    entry = {"key": "my_edge", "script": "my_edge_algo.py", "versions": history}
    (tmp_path / "registry.json").write_text(json.dumps([entry]))
    got = check(tmp_path)
    assert got.returncode == 1 and "versions of my_edge" in got.stderr and says in got.stderr


def test_private_algos_carry_their_own_versions(tmp_path):
    path = tmp_path / "registry.json"
    path.write_text(
        json.dumps(
            [
                {
                    "key": "my_edge",
                    "versions": [["2027-01-05", "first"], ["2027-02-01", "wider stop"]],
                },
                {"key": "bad", "versions": [["2027-01-05"]]},
                {"key": "none"},
            ]
        )
    )
    got = algo_versions.private_versions(str(path))
    assert got == {"my_edge": [("2027-01-05", "first"), ("2027-02-01", "wider stop")]}
    assert algo_versions.private_versions(str(tmp_path / "missing.json")) == {}
