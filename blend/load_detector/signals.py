"""Non-blocking handoff from workload detection to tuning."""

from __future__ import annotations

from queue import Empty, Full, Queue

from ..contracts import Request, WorkloadState
from .detector import WorkloadDetector, WorkloadUpdate


class TuningSignalQueue:
    def __init__(self, capacity: int = 1) -> None:
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        self._queue: Queue[WorkloadState] = Queue(maxsize=capacity)
        self.replaced_signals = 0

    def offer(self, state: WorkloadState) -> bool:
        try:
            self._queue.put_nowait(state)
        except Full:
            try:
                self._queue.get_nowait()
            except Empty:
                pass
            self._queue.put_nowait(state)
            self.replaced_signals += 1
        return True

    def take(self, timeout_ms: float = 0) -> WorkloadState | None:
        if timeout_ms < 0:
            raise ValueError("timeout_ms must be non-negative")
        try:
            if timeout_ms == 0:
                return self._queue.get_nowait()
            return self._queue.get(timeout=timeout_ms / 1000)
        except Empty:
            return None

    def drain(self) -> tuple[WorkloadState, ...]:
        states: list[WorkloadState] = []
        while True:
            state = self.take()
            if state is None:
                return tuple(states)
            states.append(state)

    def __len__(self) -> int:
        return self._queue.qsize()


class WorkloadMonitor:
    def __init__(
        self,
        *,
        detector: WorkloadDetector,
        signals: TuningSignalQueue,
    ) -> None:
        self._detector = detector
        self._signals = signals
        self._latest_update: WorkloadUpdate | None = None
        self.last_signal_accepted: bool | None = None
        self.dropped_signals = 0

    @property
    def signals(self) -> TuningSignalQueue:
        return self._signals

    @property
    def latest_update(self) -> WorkloadUpdate | None:
        return self._latest_update

    @property
    def slot_s(self) -> float:
        return self._detector.slot_s

    def observe(self, request: Request) -> WorkloadUpdate:
        update = self._detector.observe(request.received_at_ms)
        self._latest_update = update
        if update.tuning_required:
            accepted = self._signals.offer(update.state)
            self.last_signal_accepted = accepted
            if not accepted:
                self.dropped_signals += 1
        return update
