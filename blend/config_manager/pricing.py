"""Unit-safe serverless cost calculation."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite

from ..errors import BlendError


class NoTrafficError(BlendError):
    """A tuning interval has no arrival rate."""


@dataclass(frozen=True, slots=True)
class CostEstimate:
    invocation_count: int
    compute_cost_per_invocation: float
    request_cost_per_invocation: float
    cost_per_invocation: float
    total_cost: float
    batch_delay_ms: float
    estimated_latency_ms: float
    slo_feasible: bool | None


@dataclass(frozen=True, slots=True)
class Pricing:
    compute_usd_per_gb_second: float = 1.6667e-5
    request_usd_per_invocation: float = 2.0e-7
    include_request_charge: bool = False

    def __post_init__(self) -> None:
        if (
            not isfinite(self.compute_usd_per_gb_second)
            or self.compute_usd_per_gb_second < 0
        ):
            raise ValueError("compute price must be finite and non-negative")
        if (
            not isfinite(self.request_usd_per_invocation)
            or self.request_usd_per_invocation < 0
        ):
            raise ValueError("request price must be finite and non-negative")
        if not isinstance(self.include_request_charge, bool):
            raise ValueError("include_request_charge must be a boolean")

    def estimate(
        self,
        *,
        batchsize: int,
        concurrency: int,
        memory_mb: int,
        latency_ms: float,
        rate_rps: float,
        timeslot_s: float,
        slo_ms: float | None = None,
    ) -> CostEstimate:
        if type(batchsize) is not int or batchsize <= 0:
            raise ValueError("batchsize must be a positive integer")
        if type(concurrency) is not int or concurrency <= 0:
            raise ValueError("concurrency must be a positive integer")
        if type(memory_mb) is not int or memory_mb <= 0:
            raise ValueError("memory_mb must be a positive integer")
        if not isfinite(latency_ms) or latency_ms < 0:
            raise ValueError("latency_ms must be finite and non-negative")
        if not isfinite(rate_rps) or rate_rps < 0:
            raise ValueError("rate_rps must be finite and non-negative")
        if not isfinite(timeslot_s) or timeslot_s <= 0:
            raise ValueError("timeslot_s must be finite and positive")
        if rate_rps == 0:
            raise NoTrafficError("cannot estimate cost without request traffic")

        target_batch = batchsize * concurrency
        invocation_count = ceil(rate_rps * timeslot_s / target_batch)
        compute_cost = (
            (latency_ms / 1000)
            * (memory_mb / 1024)
            * self.compute_usd_per_gb_second
        )
        request_cost = (
            self.request_usd_per_invocation if self.include_request_charge else 0.0
        )
        cost_per_invocation = compute_cost + request_cost
        batch_delay_ms = target_batch / rate_rps * 1000
        estimated_latency_ms = latency_ms + batch_delay_ms
        slo_feasible = None if slo_ms is None else estimated_latency_ms <= slo_ms

        return CostEstimate(
            invocation_count=invocation_count,
            compute_cost_per_invocation=compute_cost,
            request_cost_per_invocation=request_cost,
            cost_per_invocation=cost_per_invocation,
            total_cost=invocation_count * cost_per_invocation,
            batch_delay_ms=batch_delay_ms,
            estimated_latency_ms=estimated_latency_ms,
            slo_feasible=slo_feasible,
        )
