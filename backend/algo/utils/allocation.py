"""An algo's size from the allocator (``app/core/allocator.py``, set on the dashboard), in two lines:

    self.size = Allocation(self.backend, "rsi_pullback", log)
    dollars = NOTIONAL * await self.size.today()

For purchases only: no exit or stop may depend on it."""

from collections.abc import Callable
from datetime import date

from utils.client import BackendClient
from utils.market_hours import now_ny


class Allocation:
    def __init__(self, backend: BackendClient, key: str, log: Callable[[str], None]) -> None:
        self._backend, self._key, self._log = backend, key, log
        self._today: tuple[date | None, float] = (None, 1.0)

    async def today(self) -> float:
        """Asked once a day, at the first purchase, so all of a day's purchases have one size. The usual
        size while the allocator doesn't answer (then asked again at the next purchase)."""
        day = now_ny().date()
        if self._today[0] != day:
            answer = await self._backend.get(f"/allocator/size/{self._key}", quiet=True)
            data = (answer or {}).get("data") or {}
            if not isinstance(data.get("size"), int | float):
                return 1.0
            self._today = (day, float(data["size"]))
            if data["size"] != 1:
                self._log(f"allocator: size x {data['size']:g} today ({data.get('why')})")
        return self._today[1]
