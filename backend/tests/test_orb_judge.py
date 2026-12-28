"""The judge of ORB's rule (research/judges/orb_first_five.py, R128) on made-up markets: its known answers are right,
nothing in the prices doesn't make money, a planted trend passes. The real days were read once."""

import subprocess
import sys
from pathlib import Path

JUDGE = Path(__file__).resolve().parents[2] / "research" / "judges" / "orb_first_five.py"


def test_the_judge_finds_a_planted_trend_and_nothing_in_noise():
    r = subprocess.run([sys.executable, str(JUDGE), "--dry"], capture_output=True, text=True, check=False)  # fmt: skip
    assert r.returncode == 0, r.stdout + r.stderr
    assert "known answers: all right" in r.stdout and "NEW loses money: yes" in r.stdout
    assert r.stdout.strip().endswith("dry: OK")
