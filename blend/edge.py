"""Composition for the edge ingress and request-handler path."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .contracts import InboundBatch
from .errors import IngressError
from .ingress import IngressParser
from .ports import RequestObserverPort, RouterPort, TelemetryPort
from .request_handler import DispatchOutcome, RequestHandler
from .telemetry import RunContext, TelemetryEvent


@dataclass(slots=True)
class RequestPipeline:
    ingress: IngressParser
    router: RouterPort
    handler: RequestHandler
    telemetry: TelemetryPort
    run_context: RunContext
    request_observer: RequestObserverPort | None = None
    enqueue_timeout_ms: float | None = 0

    def accept(self, event: dict[str, Any]) -> InboundBatch:
        inbound = self.ingress.parse_event(event)
        route = self.router.current()
        if (
            inbound.batchsize != route.config.batchsize
            or inbound.concurrency != route.config.concurrency
        ):
            raise IngressError(
                "request batchsize/concurrency does not match the active route"
            )
        for index, request in enumerate(inbound.requests):
            accepted = self.handler.submit(
                request,
                timeout_ms=self.enqueue_timeout_ms,
            )
            if not accepted:
                raise IngressError(
                    f"request queue is full after accepting {index} requests"
                )
            if self.request_observer is not None:
                self.request_observer.observe(request)

        self.telemetry.emit(
            TelemetryEvent(
                name="requests.accepted",
                run_id=self.run_context.run_id,
                timestamp_ms=inbound.received_at_ms,
                config_revision=route.config.revision,
                batch_id=inbound.batch_id,
                request_count=inbound.size,
            )
        )
        return inbound

    def dispatch_ready(self, max_batches: int | None = None) -> tuple[DispatchOutcome, ...]:
        outcomes: list[DispatchOutcome] = []
        while max_batches is None or len(outcomes) < max_batches:
            outcome = self.handler.dispatch_next(wait=False)
            if outcome is None:
                break
            outcomes.append(outcome)
        return tuple(outcomes)

    def close_and_drain(self) -> tuple[DispatchOutcome, ...]:
        return self.handler.close_and_drain()
