"""Coordinate queueing, batch selection, dispatch and active requests."""

from __future__ import annotations

from contextlib import contextmanager
from threading import Condition
from typing import Iterator

from ..contracts import Request
from ..ports import ClockPort, RouterPort
from .dispatcher import Dispatcher, DispatchOutcome
from .queue import BatchingQueue
from .timeout import TimeoutPolicy


class ActiveInvocationTracker:
    def __init__(self) -> None:
        self._count = 0
        self._by_route: dict[str, int] = {}
        self._condition = Condition()

    @property
    def count(self) -> int:
        with self._condition:
            return self._count

    @contextmanager
    def track(self, route_id: str) -> Iterator[None]:
        with self._condition:
            self._count += 1
            self._by_route[route_id] = self._by_route.get(route_id, 0) + 1
            self._condition.notify_all()
        try:
            yield
        finally:
            with self._condition:
                self._count -= 1
                remaining = self._by_route[route_id] - 1
                if remaining:
                    self._by_route[route_id] = remaining
                else:
                    del self._by_route[route_id]
                self._condition.notify_all()

    def wait_for_zero(self, timeout_s: float | None = None) -> bool:
        with self._condition:
            if self._count == 0:
                return True
            return self._condition.wait_for(lambda: self._count == 0, timeout_s)

    def count_for_route(self, route_id: str) -> int:
        with self._condition:
            return self._by_route.get(route_id, 0)

    def wait_for_route_zero(
        self,
        route_id: str,
        timeout_s: float | None = None,
    ) -> bool:
        with self._condition:
            return self._condition.wait_for(
                lambda: self._by_route.get(route_id, 0) == 0,
                timeout_s,
            )


class RequestHandler:
    def __init__(
        self,
        *,
        queue: BatchingQueue,
        dispatcher: Dispatcher,
        router: RouterPort,
        clock: ClockPort,
        timeout_policy: TimeoutPolicy,
    ) -> None:
        self._queue = queue
        self._dispatcher = dispatcher
        self._router = router
        self._clock = clock
        self._timeout_policy = timeout_policy
        self._active = ActiveInvocationTracker()

    @property
    def active_count(self) -> int:
        return self._active.count

    def submit(self, request: Request, timeout_ms: float | None = None) -> bool:
        return self._queue.put(request, timeout_ms=timeout_ms)

    def snapshot(self) -> tuple[Request, ...]:
        return self._queue.snapshot()

    def close(self) -> None:
        self._queue.close()

    def try_dispatch(self) -> DispatchOutcome | None:
        route = self._router.current()
        pending = self._queue.snapshot()
        if not pending:
            return None

        target_size = route.config.target_size
        if len(pending) < target_size:
            oldest = min(request.received_at_ms for request in pending)
            decision = self._timeout_policy.evaluate(
                route.config,
                current_size=len(pending),
                oldest_received_at_ms=oldest,
                now_ms=self._clock.now_ms(),
            )
            if not decision.should_flush:
                return None

        selected = self._queue.take_up_to(target_size)
        if not selected:
            return None
        queue_wait_ms = max(
            0,
            self._clock.now_ms()
            - min(request.received_at_ms for request in selected),
        )

        try:
            with self._active.track(route.route_id):
                return self._dispatcher.dispatch(
                    selected,
                    route=route,
                    queue_wait_ms=queue_wait_ms,
                )
        except Exception:
            self._queue.restore(selected)
            raise

    def dispatch_next(self, *, wait: bool = False) -> DispatchOutcome | None:
        if not wait:
            return self.try_dispatch()

        while True:
            version = self._queue.version
            outcome = self.try_dispatch()
            if outcome is not None:
                return outcome
            if self._queue.closed and not self._queue.snapshot():
                return None

            pending = self._queue.snapshot()
            wait_ms: float | None = None
            if pending:
                route = self._router.current()
                decision = self._timeout_policy.evaluate(
                    route.config,
                    current_size=len(pending),
                    oldest_received_at_ms=min(
                        request.received_at_ms for request in pending
                    ),
                    now_ms=self._clock.now_ms(),
                )
                wait_ms = max(0, decision.remaining_ms)
            self._queue.wait_for_change_since(version, wait_ms)

    def close_and_drain(self) -> tuple[DispatchOutcome, ...]:
        self._queue.close()
        outcomes: list[DispatchOutcome] = []
        while pending := self._queue.snapshot():
            route = self._router.current()
            selected = self._queue.take_up_to(route.config.target_size)
            if not selected:
                break
            queue_wait_ms = max(
                0,
                self._clock.now_ms()
                - min(request.received_at_ms for request in selected),
            )
            try:
                with self._active.track(route.route_id):
                    outcomes.append(
                        self._dispatcher.dispatch(
                            selected,
                            route=route,
                            queue_wait_ms=queue_wait_ms,
                        )
                    )
            except Exception:
                self._queue.restore(selected)
                raise
        return tuple(outcomes)

    def wait_for_active(self, timeout_s: float | None = None) -> bool:
        return self._active.wait_for_zero(timeout_s)

    def wait_for_route_active(
        self,
        route_id: str,
        timeout_s: float | None = None,
    ) -> bool:
        return self._active.wait_for_route_zero(route_id, timeout_s)
