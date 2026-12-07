"""Protocols that separate Blend modules from concrete infrastructure."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from .contracts import (
    Batch,
    BatchResult,
    LatencySample,
    Request,
    RouteRevision,
    ServingConfig,
)

if TYPE_CHECKING:
    from .telemetry import TelemetryEvent


@runtime_checkable
class ClockPort(Protocol):
    def now_ms(self) -> float: ...


@runtime_checkable
class InvokerPort(Protocol):
    def invoke(self, route: RouteRevision, batch: Batch) -> BatchResult: ...


@runtime_checkable
class PredictorPort(Protocol):
    def predict(
        self,
        *,
        batchsize: int,
        concurrency: int,
        memory_mb: int,
    ) -> float: ...


@runtime_checkable
class ProfilerPort(Protocol):
    def measure(self, config: ServingConfig) -> LatencySample: ...


@runtime_checkable
class RouterPort(Protocol):
    def current(self) -> RouteRevision: ...

    def update(self, route: RouteRevision) -> None: ...


@runtime_checkable
class ConfigStorePort(Protocol):
    def load_latest(self) -> ServingConfig | None: ...

    def save(self, config: ServingConfig) -> None: ...


@runtime_checkable
class PlatformPort(Protocol):
    def provision(self, config: ServingConfig) -> RouteRevision: ...

    def wait_until_ready(self, route: RouteRevision, timeout_s: float) -> bool: ...

    def warm(self, route: RouteRevision, request_count: int) -> None: ...

    def retire(self, route: RouteRevision) -> None: ...


@runtime_checkable
class ArtifactStorePort(Protocol):
    def path_for(self, artifact_name: str) -> Path: ...


@runtime_checkable
class TelemetryPort(Protocol):
    def emit(self, event: TelemetryEvent) -> None: ...


@runtime_checkable
class RequestObserverPort(Protocol):
    def observe(self, request: Request) -> object: ...
