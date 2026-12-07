"""Immutable values shared across Blend modules."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal

from .errors import ContractError


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{field} must be a non-empty string")
    return value


def _positive_int(value: object, field: str) -> int:
    if type(value) is not int or value <= 0:
        raise ContractError(f"{field} must be a positive integer")
    return value


def _non_negative_float(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{field} must be a finite non-negative number")
    result = float(value)
    if not isfinite(result) or result < 0:
        raise ContractError(f"{field} must be a finite non-negative number")
    return result


def _positive_float(value: object, field: str) -> float:
    result = _non_negative_float(value, field)
    if result == 0:
        raise ContractError(f"{field} must be greater than zero")
    return result


def _request_tuple(value: object) -> tuple[Request, ...]:
    if not isinstance(value, tuple) or not value:
        raise ContractError("requests must be a non-empty tuple")
    if not all(isinstance(request, Request) for request in value):
        raise ContractError("requests must contain only Request values")

    request_ids = [request.request_id for request in value]
    if len(request_ids) != len(set(request_ids)):
        raise ContractError("request IDs must be unique within a batch")
    return value


@dataclass(frozen=True, slots=True)
class Request:
    request_id: str
    payload: bytes
    content_type: str
    received_at_ms: float

    def __post_init__(self) -> None:
        _text(self.request_id, "request_id")
        if not isinstance(self.payload, bytes) or not self.payload:
            raise ContractError("payload must be non-empty bytes")
        _text(self.content_type, "content_type")
        _non_negative_float(self.received_at_ms, "received_at_ms")


@dataclass(frozen=True, slots=True)
class InboundBatch:
    batch_id: str
    batchsize: int
    concurrency: int
    requests: tuple[Request, ...]
    received_at_ms: float

    def __post_init__(self) -> None:
        _text(self.batch_id, "batch_id")
        _positive_int(self.batchsize, "batchsize")
        _positive_int(self.concurrency, "concurrency")
        _request_tuple(self.requests)
        received_at = _non_negative_float(self.received_at_ms, "received_at_ms")
        if len(self.requests) > self.batchsize * self.concurrency:
            raise ContractError("request count exceeds batchsize * concurrency")
        if any(request.received_at_ms > received_at for request in self.requests):
            raise ContractError("request timestamp cannot follow batch receipt")

    @property
    def size(self) -> int:
        return len(self.requests)

    @property
    def target_size(self) -> int:
        return self.batchsize * self.concurrency


@dataclass(frozen=True, slots=True)
class ServingConfig:
    revision: int
    batchsize: int
    concurrency: int
    memory_mb: int
    slo_ms: float

    def __post_init__(self) -> None:
        _positive_int(self.revision, "revision")
        _positive_int(self.batchsize, "batchsize")
        _positive_int(self.concurrency, "concurrency")
        _positive_int(self.memory_mb, "memory_mb")
        _positive_float(self.slo_ms, "slo_ms")

    @property
    def target_size(self) -> int:
        return self.batchsize * self.concurrency


@dataclass(frozen=True, slots=True)
class Batch:
    batch_id: str
    requests: tuple[Request, ...]
    config: ServingConfig
    created_at_ms: float

    def __post_init__(self) -> None:
        _text(self.batch_id, "batch_id")
        _request_tuple(self.requests)
        if not isinstance(self.config, ServingConfig):
            raise ContractError("config must be a ServingConfig")
        created_at = _non_negative_float(self.created_at_ms, "created_at_ms")
        if len(self.requests) > self.config.target_size:
            raise ContractError("request count exceeds configured target batch")
        if any(request.received_at_ms > created_at for request in self.requests):
            raise ContractError("request timestamp cannot follow batch creation")

    @property
    def size(self) -> int:
        return len(self.requests)

    @property
    def batchsize(self) -> int:
        return self.config.batchsize

    @property
    def concurrency(self) -> int:
        return self.config.concurrency


@dataclass(frozen=True, slots=True)
class LatencySample:
    config: ServingConfig
    latency_ms: float
    observed_at_ms: float
    cold_start: bool

    def __post_init__(self) -> None:
        if not isinstance(self.config, ServingConfig):
            raise ContractError("config must be a ServingConfig")
        _non_negative_float(self.latency_ms, "latency_ms")
        _non_negative_float(self.observed_at_ms, "observed_at_ms")
        if not isinstance(self.cold_start, bool):
            raise ContractError("cold_start must be a boolean")


@dataclass(frozen=True, slots=True)
class WorkloadState:
    arrival_rate_rps: float
    measurement_window_s: float
    change_point_detected: bool
    observed_at_ms: float

    def __post_init__(self) -> None:
        _non_negative_float(self.arrival_rate_rps, "arrival_rate_rps")
        _positive_float(self.measurement_window_s, "measurement_window_s")
        if not isinstance(self.change_point_detected, bool):
            raise ContractError("change_point_detected must be a boolean")
        _non_negative_float(self.observed_at_ms, "observed_at_ms")


@dataclass(frozen=True, slots=True)
class RouteRevision:
    route_id: str
    config: ServingConfig
    updated_at_ms: float

    def __post_init__(self) -> None:
        _text(self.route_id, "route_id")
        if not isinstance(self.config, ServingConfig):
            raise ContractError("config must be a ServingConfig")
        _non_negative_float(self.updated_at_ms, "updated_at_ms")


@dataclass(frozen=True, slots=True)
class RequestResult:
    request_id: str
    status: Literal["ok", "error"]
    inference: object | None = None
    error_code: str | None = None

    def __post_init__(self) -> None:
        _text(self.request_id, "request_id")
        if self.status not in {"ok", "error"}:
            raise ContractError("status must be 'ok' or 'error'")
        if self.status == "error":
            _text(self.error_code, "error_code")
            if self.inference is not None:
                raise ContractError("an error result cannot contain inference")
        elif self.error_code is not None:
            raise ContractError("a successful result cannot contain error_code")


@dataclass(frozen=True, slots=True)
class BatchResult:
    batch_id: str
    config_revision: int
    results: tuple[RequestResult, ...]

    def __post_init__(self) -> None:
        _text(self.batch_id, "batch_id")
        _positive_int(self.config_revision, "config_revision")
        if not isinstance(self.results, tuple) or not self.results:
            raise ContractError("results must be a non-empty tuple")
        if not all(isinstance(result, RequestResult) for result in self.results):
            raise ContractError("results must contain only RequestResult values")
        request_ids = [result.request_id for result in self.results]
        if len(request_ids) != len(set(request_ids)):
            raise ContractError("result request IDs must be unique")

    @property
    def size(self) -> int:
        return len(self.results)


__all__ = [
    "Batch",
    "BatchResult",
    "InboundBatch",
    "LatencySample",
    "Request",
    "RequestResult",
    "RouteRevision",
    "ServingConfig",
    "WorkloadState",
]
