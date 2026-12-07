"""Asynchronous, serialized configuration tuning."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from ..contracts import ServingConfig
from .gp_model import LatencyGPModel
from .store import JsonConfigStore
from .tuner import ConfigurationTuner, TuningResult


class AsyncConfigurationManager:
    def __init__(
        self,
        *,
        tuner: ConfigurationTuner,
        store: JsonConfigStore,
        model: LatencyGPModel,
        fallback: ServingConfig,
        model_path: Path | str | None = None,
    ) -> None:
        self._tuner = tuner
        self._store = store
        self._model = model
        self._fallback = fallback
        self._model_path = Path(model_path) if model_path is not None else None
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="blend-tuner",
        )

    def submit(
        self,
        *,
        rate_rps: float,
        timeslot_s: float,
        slo_ms: float,
    ) -> Future[TuningResult]:
        return self._executor.submit(
            self._run,
            rate_rps,
            timeslot_s,
            slo_ms,
        )

    def _run(
        self,
        rate_rps: float,
        timeslot_s: float,
        slo_ms: float,
    ) -> TuningResult:
        current = self._store.load_latest() or self._fallback
        result = self._tuner.optimize(
            rate_rps=rate_rps,
            timeslot_s=timeslot_s,
            slo_ms=slo_ms,
            next_revision=current.revision + 1,
            fallback=current,
        )
        if result.best is not None:
            if self._model_path is not None:
                self._model.save(self._model_path)
            self._store.save(result.config)
        return result

    def shutdown(self, *, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)

    def __enter__(self) -> AsyncConfigurationManager:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.shutdown()
