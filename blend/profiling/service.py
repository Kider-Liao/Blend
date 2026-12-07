"""Two-sample latency measurement with first-call warm-up discard."""

from __future__ import annotations

from math import isfinite
from typing import Protocol

from ..contracts import LatencySample, ServingConfig
from ..ports import ClockPort


class LatencyProbe(Protocol):
    def measure_once(self, config: ServingConfig) -> float: ...


class TwoSampleProfiler:
    def __init__(self, *, probe: LatencyProbe, clock: ClockPort) -> None:
        self._probe = probe
        self._clock = clock
        self.last_discarded_latency_ms: float | None = None

    def measure(self, config: ServingConfig) -> LatencySample:
        first = self._validated_latency(self._probe.measure_once(config))
        second = self._validated_latency(self._probe.measure_once(config))
        self.last_discarded_latency_ms = first
        return LatencySample(
            config=config,
            latency_ms=second,
            observed_at_ms=self._clock.now_ms(),
            cold_start=False,
        )

    @staticmethod
    def _validated_latency(value: float) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(float(value))
            or value < 0
        ):
            raise ValueError("probe latency must be finite and non-negative")
        return float(value)
