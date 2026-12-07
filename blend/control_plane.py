"""Periodic workload detection, tuning and live-switching controller."""

from __future__ import annotations

import logging
from concurrent.futures import TimeoutError
from dataclasses import dataclass
from threading import Event, Lock, Thread
from time import monotonic

from .clock import SystemClock
from .config_manager import AsyncConfigurationManager
from .contracts import Request, ServingConfig, WorkloadState
from .load_detector import WorkloadMonitor
from .ports import ClockPort, RouterPort, TelemetryPort
from .switching import LiveSwitchManager
from .telemetry import RunContext, TelemetryEvent, new_run_context

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ControlCycleResult:
    status: str
    workload: WorkloadState | None = None
    requested_config: ServingConfig | None = None
    switched: bool = False
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ControlPlaneSettings:
    tuning_timeout_s: float = 600
    minimum_rate_delta_rps: float = 0.01
    minimum_relative_rate_delta: float = 0.05
    idle_slot_s: float = 300

    def __post_init__(self) -> None:
        if self.tuning_timeout_s <= 0:
            raise ValueError("tuning_timeout_s must be positive")
        if self.minimum_rate_delta_rps < 0:
            raise ValueError("minimum_rate_delta_rps must be non-negative")
        if self.minimum_relative_rate_delta < 0:
            raise ValueError("minimum_relative_rate_delta must be non-negative")
        if self.idle_slot_s <= 0:
            raise ValueError("idle_slot_s must be positive")


class ControlPlaneService:
    """Run one tuning/switch decision at each adaptive workload slot."""

    def __init__(
        self,
        *,
        workload_monitor: WorkloadMonitor,
        config_manager: AsyncConfigurationManager,
        switch_manager: LiveSwitchManager,
        router: RouterPort,
        settings: ControlPlaneSettings | None = None,
        telemetry: TelemetryPort | None = None,
        clock: ClockPort | None = None,
        run_context: RunContext | None = None,
    ) -> None:
        self._workload_monitor = workload_monitor
        self._config_manager = config_manager
        self._switch_manager = switch_manager
        self._router = router
        self._settings = settings or ControlPlaneSettings()
        self._telemetry = telemetry
        self._clock = clock or SystemClock()
        self._run_context = run_context or new_run_context(self._clock)
        self._last_planned_rate: float | None = None
        self._pending_workload: WorkloadState | None = None
        self._stop = Event()
        self._run_lock = Lock()
        self._thread: Thread | None = None

    @property
    def running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    @property
    def next_slot_s(self) -> float:
        return max(1.0, self._workload_monitor.slot_s)

    def observe_request(self, request: Request) -> None:
        """Feed one request into the Load Detector without blocking on tuning."""

        self._workload_monitor.observe(request)

    def observe(self, request: Request) -> None:
        """Implement the request-observer port used by the edge pipeline."""

        self.observe_request(request)

    def run_once(self) -> ControlCycleResult:
        """Evaluate accumulated detection signals for the current slot."""

        with self._run_lock:
            pending = self._workload_monitor.signals.drain()
            if pending:
                self._pending_workload = max(
                    pending,
                    key=lambda state: state.observed_at_ms,
                )
            workload = self._pending_workload
            if workload is None:
                workload = self._initial_workload()
            if workload is None:
                return self._result("no_change")

            if workload.arrival_rate_rps <= 0:
                self._pending_workload = None
                return self._result("no_traffic", workload=workload)

            if not self._workload_changed(workload.arrival_rate_rps):
                self._pending_workload = None
                return self._result("rate_unchanged", workload=workload)

            current = self._router.current().config
            future = self._config_manager.submit(
                rate_rps=workload.arrival_rate_rps,
                timeslot_s=workload.measurement_window_s,
                slo_ms=current.slo_ms,
            )
            try:
                tuning = future.result(timeout=self._settings.tuning_timeout_s)
            except TimeoutError:
                future.cancel()
                return self._result(
                    "tuning_timeout",
                    workload=workload,
                    error="configuration tuning timed out",
                )
            except Exception as exc:
                return self._result(
                    "tuning_failed",
                    workload=workload,
                    error=f"{type(exc).__name__}: {exc}",
                )

            if tuning.best is None:
                return self._result(
                    "no_feasible_configuration",
                    workload=workload,
                    error=tuning.reason,
                )

            if not self._configuration_changed(tuning.config):
                self._last_planned_rate = workload.arrival_rate_rps
                self._pending_workload = None
                return self._result(
                    "configuration_unchanged",
                    workload=workload,
                    requested_config=tuning.config,
                )

            switch = self._switch_manager.switch(
                tuning.config,
                rate_rps=workload.arrival_rate_rps,
            )
            if not switch.success:
                return self._result(
                    "switch_failed",
                    workload=workload,
                    requested_config=tuning.config,
                    error=switch.error,
                )

            self._last_planned_rate = workload.arrival_rate_rps
            self._pending_workload = None
            self._emit(
                "control_plane.switched",
                tuning.config,
                workload.arrival_rate_rps,
            )
            return self._result(
                "switched",
                workload=workload,
                requested_config=tuning.config,
                switched=True,
            )

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = Thread(
            target=self._run_loop,
            name="blend-control-plane",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout_s: float = 10) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout_s)
            if thread.is_alive():
                raise RuntimeError("control-plane thread did not stop in time")
        self._thread = None

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            started = monotonic()
            try:
                result = self.run_once()
                if result.error is not None:
                    log.warning("control cycle: %s", result)
                elif result.status not in {"no_change", "rate_unchanged"}:
                    log.info("control cycle: %s", result)
            except Exception:
                log.exception("unexpected control-plane cycle failure")

            slot_s = self.next_slot_s
            elapsed_s = monotonic() - started
            self._stop.wait(max(0.0, slot_s - elapsed_s))

    def _workload_changed(self, rate_rps: float) -> bool:
        if self._last_planned_rate is None:
            return True
        absolute = abs(rate_rps - self._last_planned_rate)
        relative = absolute / max(self._last_planned_rate, 1e-9)
        return (
            absolute >= self._settings.minimum_rate_delta_rps
            and relative >= self._settings.minimum_relative_rate_delta
        )

    def _initial_workload(self) -> WorkloadState | None:
        if self._last_planned_rate is not None:
            return None
        latest = self._workload_monitor.latest_update
        if latest is None or latest.state.arrival_rate_rps <= 0:
            return None
        age_ms = self._clock.now_ms() - latest.state.observed_at_ms
        if age_ms > self._settings.idle_slot_s * 1000:
            return None
        return latest.state

    def _configuration_changed(self, config: ServingConfig) -> bool:
        current = self._router.current().config
        return (
            config.batchsize,
            config.concurrency,
            config.memory_mb,
            config.slo_ms,
        ) != (
            current.batchsize,
            current.concurrency,
            current.memory_mb,
            current.slo_ms,
        )

    def _emit(
        self,
        name: str,
        config: ServingConfig,
        rate_rps: float,
    ) -> None:
        if self._telemetry is None:
            return
        self._telemetry.emit(
            TelemetryEvent(
                name=name,
                run_id=self._run_context.run_id,
                timestamp_ms=self._clock.now_ms(),
                config_revision=config.revision,
                request_count=None,
            )
        )

    def _result(
        self,
        status: str,
        *,
        workload: WorkloadState | None = None,
        requested_config: ServingConfig | None = None,
        switched: bool = False,
        error: str | None = None,
    ) -> ControlCycleResult:
        return ControlCycleResult(
            status=status,
            workload=workload,
            requested_config=requested_config,
            switched=switched,
            error=error,
        )
