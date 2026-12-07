"""Coordinate live switch preparation, redirect, drain and rollback."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, isfinite
from threading import Lock
from typing import Protocol

from ..clock import SystemClock
from ..contracts import RouteRevision, ServingConfig
from ..ports import ClockPort, PlatformPort, RouterPort, TelemetryPort
from ..routing import AtomicRouter
from ..telemetry import RunContext, TelemetryEvent, new_run_context
from .state_machine import SwitchState, SwitchStateMachine


class Drainable(Protocol):
    def wait_for_route_active(
        self,
        route_id: str,
        timeout_s: float | None = None,
    ) -> bool: ...


class MutableRouter(RouterPort, Protocol):
    def restore(self, route: RouteRevision) -> None: ...


WarmupPolicy = Callable[[float, ServingConfig], int]


def default_warmup_policy(rate_rps: float, config: ServingConfig) -> int:
    return max(1, ceil(rate_rps))


@dataclass(frozen=True, slots=True)
class SwitchResult:
    success: bool
    state: SwitchState
    previous: RouteRevision
    new: RouteRevision | None
    warmed_requests: int
    error: str | None = None


class LiveSwitchManager:
    def __init__(
        self,
        *,
        platform: PlatformPort,
        router: AtomicRouter | MutableRouter,
        state_machine: SwitchStateMachine,
        drainable: Drainable,
        readiness_timeout_s: float = 30,
        drain_timeout_s: float = 30,
        warmup_policy: WarmupPolicy = default_warmup_policy,
        telemetry: TelemetryPort | None = None,
        clock: ClockPort | None = None,
        run_context: RunContext | None = None,
    ) -> None:
        if readiness_timeout_s <= 0 or drain_timeout_s <= 0:
            raise ValueError("switch timeouts must be positive")
        self._platform = platform
        self._router = router
        self._state_machine = state_machine
        self._drainable = drainable
        self._readiness_timeout_s = readiness_timeout_s
        self._drain_timeout_s = drain_timeout_s
        self._warmup_policy = warmup_policy
        self._telemetry = telemetry
        self._clock = clock or SystemClock()
        self._run_context = run_context or new_run_context(self._clock)
        self._switch_lock = Lock()

    def switch(self, config: ServingConfig, *, rate_rps: float) -> SwitchResult:
        if not isfinite(rate_rps) or rate_rps <= 0:
            raise ValueError("rate_rps must be finite and positive")
        with self._switch_lock:
            return self._switch_locked(config, rate_rps=rate_rps)

    def _switch_locked(
        self,
        config: ServingConfig,
        *,
        rate_rps: float,
    ) -> SwitchResult:
        started_at_ms = self._clock.now_ms()
        previous = self._router.current()
        if self._state_machine.state is not SwitchState.IDLE:
            if self._state_machine.state in {
                SwitchState.COMPLETED,
                SwitchState.ROLLED_BACK,
                SwitchState.FAILED,
            }:
                self._state_machine.reset()
            else:
                raise RuntimeError("another switch is already active")

        candidate: RouteRevision | None = None
        warmed_requests = 0
        redirected = False
        self._state_machine.transition(SwitchState.PROVISIONING)
        self._emit("switch.started", config.revision)
        try:
            candidate = self._platform.provision(config)
            if not self._platform.wait_until_ready(
                candidate,
                timeout_s=self._readiness_timeout_s,
            ):
                raise RuntimeError("new function did not become ready")

            self._state_machine.transition(SwitchState.WARMING)
            warmed_requests = self._warmup_policy(rate_rps, config)
            self._platform.warm(candidate, warmed_requests)
            if not self._platform.wait_until_ready(
                candidate,
                timeout_s=self._readiness_timeout_s,
            ):
                raise RuntimeError("warmed function is not ready")
            self._state_machine.transition(SwitchState.READY)

            self._state_machine.transition(SwitchState.REDIRECTING)
            self._router.update(candidate)
            redirected = True
            self._state_machine.transition(SwitchState.DRAINING)
            if not self._drainable.wait_for_route_active(
                previous.route_id,
                self._drain_timeout_s,
            ):
                self._state_machine.transition(SwitchState.FAILED)
                self._emit(
                    "switch.failed",
                    config.revision,
                    error_reason="DrainTimeout",
                    duration_ms=self._clock.now_ms() - started_at_ms,
                )
                return SwitchResult(
                    success=False,
                    state=self._state_machine.state,
                    previous=previous,
                    new=candidate,
                    warmed_requests=warmed_requests,
                    error="old route did not drain before the deadline",
                )

            self._platform.retire(previous)
            self._state_machine.transition(SwitchState.COMPLETED)
            self._emit(
                "switch.completed",
                config.revision,
                duration_ms=self._clock.now_ms() - started_at_ms,
            )
            return SwitchResult(
                success=True,
                state=self._state_machine.state,
                previous=previous,
                new=candidate,
                warmed_requests=warmed_requests,
            )
        except Exception as exc:
            rollback_error = self._rollback(
                previous=previous,
                candidate=candidate,
                redirected=redirected,
            )
            error = str(exc)
            if rollback_error:
                error = f"{error}; rollback failed: {rollback_error}"
            self._emit(
                "switch.failed",
                config.revision,
                error_reason=type(exc).__name__,
                duration_ms=self._clock.now_ms() - started_at_ms,
            )
            return SwitchResult(
                success=False,
                state=self._state_machine.state,
                previous=previous,
                new=None,
                warmed_requests=warmed_requests,
                error=error,
            )

    def _rollback(
        self,
        *,
        previous: RouteRevision,
        candidate: RouteRevision | None,
        redirected: bool,
    ) -> str | None:
        errors: list[str] = []
        try:
            self._state_machine.transition(SwitchState.ROLLING_BACK)
        except Exception as exc:
            errors.append(str(exc))

        if redirected:
            try:
                self._router.restore(previous)  # type: ignore[attr-defined]
            except Exception as exc:
                errors.append(str(exc))
        if candidate is not None:
            try:
                self._platform.retire(candidate)
            except Exception as exc:
                errors.append(str(exc))
        try:
            self._state_machine.transition(
                SwitchState.FAILED if errors else SwitchState.ROLLED_BACK
            )
        except Exception as exc:
            errors.append(str(exc))
        return "; ".join(errors) if errors else None

    def _emit(
        self,
        name: str,
        revision: int,
        *,
        duration_ms: float | None = None,
        error_reason: str | None = None,
    ) -> None:
        if self._telemetry is None:
            return
        self._telemetry.emit(
            TelemetryEvent(
                name=name,
                run_id=self._run_context.run_id,
                timestamp_ms=self._clock.now_ms(),
                config_revision=revision,
                duration_ms=duration_ms,
                error_reason=error_reason,
            )
        )
