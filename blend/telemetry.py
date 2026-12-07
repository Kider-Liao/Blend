"""Structured run context and safe application events."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from threading import Lock
from typing import Any, TextIO

from .errors import ContractError
from .ports import ClockPort


def _non_empty(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{field} must be a non-empty string")
    return value


def _optional_non_negative(value: object, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{field} must be a finite non-negative number")
    result = float(value)
    if not isfinite(result) or result < 0:
        raise ContractError(f"{field} must be a finite non-negative number")
    return result


def _required_non_negative(value: object, field: str) -> float:
    result = _optional_non_negative(value, field)
    if result is None:
        raise ContractError(f"{field} must be a finite non-negative number")
    return result


@dataclass(frozen=True, slots=True)
class RunContext:
    run_id: str
    created_at_ms: float

    def __post_init__(self) -> None:
        _non_empty(self.run_id, "run_id")
        _required_non_negative(self.created_at_ms, "created_at_ms")


@dataclass(frozen=True, slots=True)
class TelemetryEvent:
    name: str
    run_id: str
    timestamp_ms: float
    config_revision: int | None = None
    batch_id: str | None = None
    request_count: int | None = None
    queue_wait_ms: float | None = None
    duration_ms: float | None = None
    error_reason: str | None = None

    def __post_init__(self) -> None:
        _non_empty(self.name, "name")
        _non_empty(self.run_id, "run_id")
        _required_non_negative(self.timestamp_ms, "timestamp_ms")
        if self.config_revision is not None and (
            type(self.config_revision) is not int or self.config_revision <= 0
        ):
            raise ContractError("config_revision must be a positive integer")
        if self.batch_id is not None:
            _non_empty(self.batch_id, "batch_id")
        if self.request_count is not None and (
            type(self.request_count) is not int or self.request_count < 0
        ):
            raise ContractError("request_count must be a non-negative integer")
        _optional_non_negative(self.queue_wait_ms, "queue_wait_ms")
        _optional_non_negative(self.duration_ms, "duration_ms")
        if self.error_reason is not None:
            _non_empty(self.error_reason, "error_reason")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "run_id": self.run_id,
            "timestamp_ms": self.timestamp_ms,
            "config_revision": self.config_revision,
            "batch_id": self.batch_id,
            "request_count": self.request_count,
            "queue_wait_ms": self.queue_wait_ms,
            "duration_ms": self.duration_ms,
            "error_reason": self.error_reason,
        }


def new_run_context(
    clock: ClockPort,
    *,
    id_factory: Callable[[], object] = uuid.uuid4,
) -> RunContext:
    return RunContext(
        run_id=str(id_factory()),
        created_at_ms=clock.now_ms(),
    )


class InMemoryTelemetry:
    def __init__(self) -> None:
        self._events: list[TelemetryEvent] = []
        self._lock = Lock()

    def emit(self, event: TelemetryEvent) -> None:
        with self._lock:
            self._events.append(event)

    @property
    def events(self) -> tuple[TelemetryEvent, ...]:
        with self._lock:
            return tuple(self._events)


class JsonLineTelemetry:
    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._lock = Lock()

    def emit(self, event: TelemetryEvent) -> None:
        line = json.dumps(
            event.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
        )
        with self._lock:
            self._stream.write(line + "\n")
            self._stream.flush()
