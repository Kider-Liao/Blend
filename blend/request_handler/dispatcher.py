"""Create one batch snapshot and invoke one route revision."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass

from ..contracts import Batch, BatchResult, Request, RouteRevision
from ..errors import BlendError
from ..ports import ClockPort, InvokerPort, RouterPort


class DispatchError(BlendError):
    """The invoker returned a result inconsistent with the dispatched batch."""


@dataclass(frozen=True, slots=True)
class DispatchOutcome:
    route: RouteRevision
    batch: Batch
    result: BatchResult
    queue_wait_ms: float
    invocation_duration_ms: float


class Dispatcher:
    def __init__(
        self,
        *,
        router: RouterPort,
        invoker: InvokerPort,
        clock: ClockPort,
        id_factory: Callable[[], str] | None = None,
    ) -> None:
        self._router = router
        self._invoker = invoker
        self._clock = clock
        self._id_factory = id_factory or (lambda: uuid.uuid4().hex)

    def dispatch(
        self,
        requests: tuple[Request, ...],
        *,
        route: RouteRevision | None = None,
        queue_wait_ms: float = 0,
    ) -> DispatchOutcome:
        if not isinstance(requests, tuple) or not requests:
            raise DispatchError("requests must be a non-empty tuple")
        if not all(isinstance(request, Request) for request in requests):
            raise DispatchError("requests must contain only Request values")
        if queue_wait_ms < 0:
            raise DispatchError("queue_wait_ms must be non-negative")

        selected_route = route or self._router.current()
        request_ids = [request.request_id for request in requests]
        if len(request_ids) != len(set(request_ids)):
            raise DispatchError("request IDs must be unique")
        if len(requests) > selected_route.config.target_size:
            raise DispatchError("requests exceed the selected route target batch")

        batch = Batch(
            batch_id=self._id_factory(),
            requests=requests,
            config=selected_route.config,
            created_at_ms=self._clock.now_ms(),
        )
        invocation_started_at_ms = self._clock.now_ms()
        result = self._invoker.invoke(selected_route, batch)
        invocation_duration_ms = max(
            0,
            self._clock.now_ms() - invocation_started_at_ms,
        )
        self._validate_result(batch, result)
        return DispatchOutcome(
            route=selected_route,
            batch=batch,
            result=result,
            queue_wait_ms=float(queue_wait_ms),
            invocation_duration_ms=invocation_duration_ms,
        )

    @staticmethod
    def _validate_result(batch: Batch, result: BatchResult) -> None:
        if result.batch_id != batch.batch_id:
            raise DispatchError("invoker returned a different batch ID")
        if result.config_revision != batch.config.revision:
            raise DispatchError("invoker returned a different configuration revision")
        if [item.request_id for item in result.results] != [
            request.request_id for request in batch.requests
        ]:
            raise DispatchError("invoker result order does not match batch requests")
