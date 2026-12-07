"""Clock implementations used by deterministic components."""

from __future__ import annotations

import time


class SystemClock:
    """Monotonic millisecond clock for production processes."""

    def now_ms(self) -> float:
        return time.monotonic_ns() / 1_000_000
