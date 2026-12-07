"""Combine arrival rates and change-point detection into workload state."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from ..contracts import WorkloadState
from .arrivals import ArrivalRateTracker, RateObservation
from .cpd import (
    BayesianIntervalChangePointDetector,
    ChangePointDecision,
    ChangePointDetector,
)


@dataclass(frozen=True, slots=True)
class WorkloadDetectorConfig:
    initial_slot_s: float = 300
    change_point_history_s: float = 300
    min_slot_s: float = 1
    max_slot_s: float = 300
    arrival_history_s: float = 300

    def __post_init__(self) -> None:
        if (
            self.initial_slot_s <= 0
            or self.change_point_history_s <= 0
            or self.min_slot_s <= 0
            or self.max_slot_s < self.min_slot_s
            or self.arrival_history_s <= 0
        ):
            raise ValueError("workload detector windows are invalid")
        if not self.min_slot_s <= self.initial_slot_s <= self.max_slot_s:
            raise ValueError("initial_slot_s must lie within slot bounds")


@dataclass(frozen=True, slots=True)
class WorkloadUpdate:
    state: WorkloadState
    tuning_required: bool
    rate_observation: RateObservation | None
    change_decision: ChangePointDecision | None


class WorkloadDetector:
    def __init__(
        self,
        *,
        config: WorkloadDetectorConfig | None = None,
        arrivals: ArrivalRateTracker | None = None,
        change_detector: ChangePointDetector | None = None,
    ) -> None:
        self._config = config or WorkloadDetectorConfig()
        self._arrivals = arrivals or ArrivalRateTracker(
            history_s=self._config.arrival_history_s
        )
        self._change_detector = (
            change_detector or BayesianIntervalChangePointDetector()
        )
        self._first_arrival_ms: float | None = None
        self._last_change_ms: float | None = None
        self._requests_since_change = 0
        self._slot_s = self._config.initial_slot_s
        self._change_points: deque[float] = deque()
        self._last_rate_rps = 0.0

    @property
    def slot_s(self) -> float:
        return self._slot_s

    def observe(self, arrival_ms: float) -> WorkloadUpdate:
        observation = self._arrivals.observe(arrival_ms)
        timestamp = float(arrival_ms)
        if self._first_arrival_ms is None:
            self._first_arrival_ms = timestamp
        self._requests_since_change += 1

        decision: ChangePointDecision | None = None
        changed = False
        if observation is not None:
            decision = self._change_detector.observe_interarrival(
                observation.interval_ms / 1000,
                observed_at_ms=timestamp,
            )
            changed = decision.changed

        if changed:
            self._last_change_ms = timestamp
            self._requests_since_change = 1
            self._record_change_point(timestamp)

        rate_start_ms = (
            self._last_change_ms
            if self._last_change_ms is not None
            else self._first_arrival_ms
        )
        if rate_start_ms is None:
            rate_rps = 0.0
        else:
            elapsed_s = (timestamp - rate_start_ms) / 1000
            if elapsed_s > 0:
                rate_rps = self._requests_since_change / elapsed_s
            elif observation is not None:
                rate_rps = observation.rate_rps
            else:
                rate_rps = self._last_rate_rps
        self._last_rate_rps = rate_rps

        state = WorkloadState(
            arrival_rate_rps=rate_rps,
            measurement_window_s=self._slot_s,
            change_point_detected=changed,
            observed_at_ms=timestamp,
        )
        return WorkloadUpdate(
            state=state,
            tuning_required=changed,
            rate_observation=observation,
            change_decision=decision,
        )

    def _record_change_point(self, timestamp_ms: float) -> None:
        self._change_points.append(timestamp_ms)
        cutoff = timestamp_ms - self._config.change_point_history_s * 1000
        while self._change_points and self._change_points[0] < cutoff:
            self._change_points.popleft()

        if len(self._change_points) < 2:
            self._slot_s = self._config.initial_slot_s
            return

        intervals_s = [
            (later - earlier) / 1000
            for earlier, later in zip(
                self._change_points,
                list(self._change_points)[1:],
            )
        ]
        average_s = sum(intervals_s) / len(intervals_s)
        self._slot_s = min(
            self._config.max_slot_s,
            max(self._config.min_slot_s, average_s),
        )
