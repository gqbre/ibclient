"""Where the repository's folders are. A module that reads or writes a file takes its location from
here, never by counting folders up from itself: moved one level down, it would quietly read no ``.env``
or write its recordings where nothing backs them up."""

from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2]
REPO = BACKEND.parent
ENV = REPO / ".env"
SERVER_LOGS = REPO / "logs"
ALGO = BACKEND / "algo"
ALGO_LOGS = ALGO / "logs"
DATA = BACKEND / "backtest" / "data"
