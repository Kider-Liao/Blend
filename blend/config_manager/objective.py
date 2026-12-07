"""Feasibility and cost objective over pruned candidates."""

from __future__ import annotations

from dataclasses import dataclass

from .pricing import CostEstimate, Pricing
from .search_space import ProviderPolicy, ServingCandidate


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    candidate: ServingCandidate
    latency_ms: float
    feasible: bool
    cost: CostEstimate | None
    reason: str | None = None


class ConfigurationObjective:
    def __init__(
        self,
        *,
        pricing: Pricing | None = None,
        policy: ProviderPolicy | None = None,
    ) -> None:
        self._pricing = pricing or Pricing()
        self._policy = policy or ProviderPolicy()

    def evaluate(
        self,
        candidate: ServingCandidate,
        *,
        latency_ms: float,
        rate_rps: float,
        timeslot_s: float,
        slo_ms: float,
    ) -> CandidateEvaluation:
        reason = self._configuration_violation(candidate)
        if reason is not None:
            return CandidateEvaluation(
                candidate=candidate,
                latency_ms=latency_ms,
                feasible=False,
                cost=None,
                reason=reason,
            )

        cost = self._pricing.estimate(
            batchsize=candidate.batchsize,
            concurrency=candidate.concurrency,
            memory_mb=candidate.memory_mb,
            latency_ms=latency_ms,
            rate_rps=rate_rps,
            timeslot_s=timeslot_s,
            slo_ms=slo_ms,
        )
        if not cost.slo_feasible:
            return CandidateEvaluation(
                candidate=candidate,
                latency_ms=latency_ms,
                feasible=False,
                cost=cost,
                reason="slo",
            )
        return CandidateEvaluation(
            candidate=candidate,
            latency_ms=latency_ms,
            feasible=True,
            cost=cost,
        )

    def best(
        self,
        evaluations: tuple[CandidateEvaluation, ...],
    ) -> CandidateEvaluation | None:
        feasible = [
            evaluation
            for evaluation in evaluations
            if evaluation.feasible and evaluation.cost is not None
        ]
        if not feasible:
            return None
        return min(feasible, key=lambda item: item.cost.total_cost)

    def _configuration_violation(
        self,
        candidate: ServingCandidate,
    ) -> str | None:
        policy = self._policy
        if not policy.memory_min_mb <= candidate.memory_mb <= policy.memory_max_mb:
            return "memory_bounds"
        if candidate.memory_mb % policy.memory_quantum_mb:
            return "memory_quantum"
        if candidate.concurrency > policy.cpu_cores_for_memory(candidate.memory_mb):
            return "cpu_limit"
        if candidate.target_batch > policy.max_total_batch:
            return "batch_limit"
        if candidate.memory_mb < policy.required_memory_mb(candidate.target_batch):
            return "memory_requirement"
        return None
