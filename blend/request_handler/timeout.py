"""Adaptive batching timeout from the current queue state."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite

from ..contracts import ServingConfig
from ..errors import ContractError
from ..ports import PredictorPort


@dataclass(frozen=True, slots=True)
class TimeoutDecision:
    current_size: int
    next_per_chunk_size: int
    predicted_latency_ms: float
    elapsed_ms: float
    remaining_ms: float
    should_flush: bool
    prediction_ok: bool


class TimeoutPolicy:
    def __init__(self, predictor: PredictorPort) -> None:
        self._predictor = predictor

    def evaluate(
        self,
        config: ServingConfig,
        *,
        current_size: int,
        oldest_received_at_ms: float,
        now_ms: float,
    ) -> TimeoutDecision:
        if type(current_size) is not int or current_size <= 0:
            raise ContractError("current_size must be positive")
        if current_size > config.target_size:
            raise ContractError("current_size exceeds configured target batch")
        if oldest_received_at_ms < 0 or now_ms < oldest_received_at_ms:
            raise ContractError("timestamps must satisfy 0 <= oldest <= now")

        elapsed_ms = float(now_ms - oldest_received_at_ms)
        if current_size == config.target_size:
            return TimeoutDecision(
                current_size=current_size,
                next_per_chunk_size=config.batchsize,
                predicted_latency_ms=0,
                elapsed_ms=elapsed_ms,
                remaining_ms=0,
                should_flush=True,
                prediction_ok=True,
            )

        next_total = current_size + 1
        next_per_chunk = ceil(next_total / config.concurrency)
        prediction_ok = True
        try:
            predicted_latency_ms = self._predictor.predict(
                batchsize=next_per_chunk,
                concurrency=config.concurrency,
                memory_mb=config.memory_mb,
            )
            if (
                isinstance(predicted_latency_ms, bool)
                or not isinstance(predicted_latency_ms, (int, float))
                or not isfinite(float(predicted_latency_ms))
                or predicted_latency_ms < 0
            ):
                raise ValueError("predictor returned an invalid latency")
        except Exception:
            prediction_ok = False
            predicted_latency_ms = config.slo_ms

        remaining_ms = config.slo_ms - float(predicted_latency_ms) - elapsed_ms
        return TimeoutDecision(
            current_size=current_size,
            next_per_chunk_size=next_per_chunk,
            predicted_latency_ms=float(predicted_latency_ms),
            elapsed_ms=elapsed_ms,
            remaining_ms=remaining_ms,
            should_flush=remaining_ms <= 0,
            prediction_ok=prediction_ok,
        )
