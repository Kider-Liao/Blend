"""Manage the dedicated serverless function used for latency probes."""

from __future__ import annotations

from typing import Protocol

from ..contracts import RouteRevision, ServingConfig
from ..platform.aws import PlatformReadinessError
from ..ports import PlatformPort


class ProfilingPlatform(PlatformPort, Protocol):
    def probe(self, route: RouteRevision, config: ServingConfig) -> float: ...


class GetLatencyFunction:
    def __init__(
        self,
        *,
        platform: ProfilingPlatform,
        readiness_timeout_s: float = 30,
    ) -> None:
        if readiness_timeout_s <= 0:
            raise ValueError("readiness_timeout_s must be positive")
        self._platform = platform
        self._readiness_timeout_s = readiness_timeout_s
        self._route: RouteRevision | None = None

    @property
    def route(self) -> RouteRevision | None:
        return self._route

    def measure_once(self, config: ServingConfig) -> float:
        key = (
            config.batchsize,
            config.concurrency,
            config.memory_mb,
        )
        current_key = (
            (
                self._route.config.batchsize,
                self._route.config.concurrency,
                self._route.config.memory_mb,
            )
            if self._route is not None
            else None
        )
        if self._route is None or key != current_key:
            previous = self._route
            candidate = self._platform.provision(config)
            if not self._platform.wait_until_ready(
                candidate,
                timeout_s=self._readiness_timeout_s,
            ):
                self._platform.retire(candidate)
                raise PlatformReadinessError("GetLatency function did not become ready")
            self._route = candidate
            if previous is not None:
                self._platform.retire(previous)
        return self._platform.probe(self._route, config)

    def close(self) -> None:
        if self._route is not None:
            self._platform.retire(self._route)
            self._route = None
