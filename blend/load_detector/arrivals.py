"""Validate request timestamps and derive inter-arrival rates."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import isfinite

from ..errors import BlendError


class ArrivalOrderError(BlendError):
    """Arrival timestamps moved backwards."""


@dataclass(frozen=True, slots=True)
class RateObservation:
    previous_arrival_ms: float
    arrival_ms: float
    interval_ms: float
    rate_rps: float


class ArrivalRateTracker:
    def __init__(self, history_s: float = 300) -> None:
        if history_s <= 0:
            raise ValueError("history_s must be positive")
        self._history_ms = float(history_s) * 1000
        self._last_arrival_ms: float | None = None
        self._last_rate_rps: float | None = None
        self._recent: deque[RateObservation] = deque()

    @property
    def last_rate_rps(self) -> float | None:
        return self._last_rate_rps

    def observe(self, arrival_ms: float) -> RateObservation | None:
        if (
            isinstance(arrival_ms, bool)
            or not isinstance(arrival_ms, (int, float))
            or not isfinite(float(arrival_ms))
            or arrival_ms < 0
        ):
            raise ValueError("arrival_ms must be finite and non-negative")
        timestamp = float(arrival_ms)

        if self._last_arrival_ms is None:
            self._last_arrival_ms = timestamp
            return None
        if timestamp < self._last_arrival_ms:
            raise ArrivalOrderError(
                f"arrival timestamp moved backwards: "
                f"{timestamp} < {self._last_arrival_ms}"
            )
        if timestamp == self._last_arrival_ms:
            return None

        previous = self._last_arrival_ms
        interval_ms = timestamp - previous
        rate_rps = 1000 / interval_ms
        self._last_arrival_ms = timestamp
        self._last_rate_rps = rate_rps

        observation = RateObservation(
            previous_arrival_ms=previous,
            arrival_ms=timestamp,
            interval_ms=interval_ms,
            rate_rps=rate_rps,
        )
        self._recent.append(observation)
        self._evict(timestamp)
        return observation

    def recent(self, now_ms: float | None = None) -> tuple[RateObservation, ...]:
        if now_ms is None:
            now_ms = self._last_arrival_ms
        if now_ms is not None:
            self._evict(float(now_ms))
        return tuple(self._recent)

    def _evict(self, now_ms: float) -> None:
        threshold = now_ms - self._history_ms
        while self._recent and self._recent[0].arrival_ms < threshold:
            self._recent.popleft()
