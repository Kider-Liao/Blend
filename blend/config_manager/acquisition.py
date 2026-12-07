"""Cost-aware constrained expected improvement."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, exp, isfinite

from scipy.stats import norm

from .gp_model import LatencyPrediction
from .search_space import ServingCandidate


@dataclass(frozen=True, slots=True)
class AcquisitionConfig:
    xi: float = 0.005

    def __post_init__(self) -> None:
        if not isfinite(self.xi) or self.xi < 0:
            raise ValueError("xi must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class AcquisitionScore:
    expected_improvement: float
    slo_penalty: float
    constrained_ei: float
    predicted_cost: float
    predicted_total_latency_ms: float


def constrained_ei(
    *,
    candidate: ServingCandidate,
    prediction: LatencyPrediction,
    rate_rps: float,
    timeslot_s: float,
    slo_ms: float,
    best_cost: float,
    config: AcquisitionConfig | None = None,
) -> AcquisitionScore:
    config = config or AcquisitionConfig()
    if not isfinite(rate_rps) or rate_rps <= 0:
        raise ValueError("rate_rps must be finite and positive")
    if not isfinite(timeslot_s) or timeslot_s <= 0:
        raise ValueError("timeslot_s must be finite and positive")
    if not isfinite(slo_ms) or slo_ms <= 0:
        raise ValueError("slo_ms must be finite and positive")
    if not isfinite(best_cost) or best_cost < 0:
        raise ValueError("best_cost must be finite and non-negative")

    target_batch = candidate.target_batch
    invocation_count = ceil(rate_rps * timeslot_s / target_batch)
    alpha = invocation_count * candidate.memory_mb / 1024
    mean_cost = alpha * prediction.mean_ms / 1000
    std_cost = alpha * prediction.std_ms / 1000

    if std_cost == 0:
        expected_improvement = max(0.0, best_cost - mean_cost - config.xi)
    else:
        improvement = best_cost - mean_cost - config.xi
        z_score = improvement / std_cost
        expected_improvement = (
            improvement * norm.cdf(z_score) + std_cost * norm.pdf(z_score)
        )

    batch_delay_ms = target_batch / rate_rps * 1000
    predicted_total_latency_ms = prediction.mean_ms + batch_delay_ms
    if predicted_total_latency_ms <= slo_ms:
        penalty = 1.0
    else:
        penalty = exp(slo_ms - predicted_total_latency_ms)

    return AcquisitionScore(
        expected_improvement=max(0.0, expected_improvement),
        slo_penalty=penalty,
        constrained_ei=max(0.0, expected_improvement) * penalty,
        predicted_cost=mean_cost,
        predicted_total_latency_ms=predicted_total_latency_ms,
    )
