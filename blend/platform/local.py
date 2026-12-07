"""In-process platform used by the standalone local runner."""

from __future__ import annotations

import uuid
from threading import Lock

from ..clock import SystemClock
from ..contracts import Batch, BatchResult, Request, RouteRevision, ServingConfig
from ..ports import ClockPort
from ..serving import BatchFunction, ModelAdapter, WarmModelRuntime


class LocalPlatformAdapter:
    """Execute batches inside the current process without Lambda."""

    def __init__(
        self,
        *,
        adapter: ModelAdapter[object, object],
        workers: int,
        warmup_payload: bytes,
        warmup_content_type: str,
        clock: ClockPort | None = None,
    ) -> None:
        self._clock = clock or SystemClock()
        self._warmup_payload = warmup_payload
        self._warmup_content_type = warmup_content_type
        runtime = WarmModelRuntime(adapter, workers=workers)
        self._function = BatchFunction(runtime=runtime)
        self._routes: dict[str, RouteRevision] = {}
        self._lock = Lock()

    def provision(self, config: ServingConfig) -> RouteRevision:
        self._function.start()
        route = RouteRevision(
            route_id=f"local-{config.revision}-{uuid.uuid4().hex[:8]}",
            config=config,
            updated_at_ms=self._clock.now_ms(),
        )
        with self._lock:
            self._routes[route.route_id] = route
        return route

    def wait_until_ready(self, route: RouteRevision, timeout_s: float) -> bool:
        with self._lock:
            return route.route_id in self._routes

    def warm(self, route: RouteRevision, request_count: int) -> None:
        for index in range(request_count):
            self._invoke_dummy(route, suffix=f"warm-{index}")

    def probe(self, route: RouteRevision, config: ServingConfig) -> float:
        started = self._clock.now_ms()
        self._invoke_dummy(route, suffix="probe", config=config)
        return max(0.0, self._clock.now_ms() - started)

    def invoke(self, route: RouteRevision, batch: Batch) -> BatchResult:
        with self._lock:
            if route.route_id not in self._routes:
                raise RuntimeError(f"local route is not active: {route.route_id}")
        return self._function.invoke(batch)

    def retire(self, route: RouteRevision) -> None:
        with self._lock:
            self._routes.pop(route.route_id, None)

    def close(self) -> None:
        self._function.close()

    def _invoke_dummy(
        self,
        route: RouteRevision,
        *,
        suffix: str,
        config: ServingConfig | None = None,
    ) -> None:
        config = config or route.config
        requests = tuple(
            Request(
                request_id=f"{route.route_id}-{suffix}-{index}",
                payload=self._warmup_payload,
                content_type=self._warmup_content_type,
                received_at_ms=self._clock.now_ms(),
            )
            for index in range(config.target_size)
        )
        batch = Batch(
            batch_id=f"{route.route_id}-{suffix}",
            requests=requests,
            config=config,
            created_at_ms=self._clock.now_ms(),
        )
        self.invoke(route, batch)
