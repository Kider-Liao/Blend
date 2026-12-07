"""Online configuration tuning over a pruned candidate space."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from ..clock import SystemClock
from ..contracts import ServingConfig
from ..ports import ClockPort, ProfilerPort
from .acquisition import AcquisitionConfig, constrained_ei
from .gp_model import LatencyGPModel
from .objective import CandidateEvaluation, ConfigurationObjective
from .search_space import SearchSpace, ServingCandidate


@dataclass(frozen=True, slots=True)
class TuningConfig:
    initial_points: int = 6
    max_iterations: int = 8
    convergence_patience: int = 2
    max_candidates_per_iteration: int = 256
    acquisition: AcquisitionConfig = AcquisitionConfig()

    def __post_init__(self) -> None:
        if self.initial_points <= 0:
            raise ValueError("initial_points must be positive")
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be positive")
        if self.convergence_patience <= 0:
            raise ValueError("convergence_patience must be positive")
        if self.max_candidates_per_iteration <= 0:
            raise ValueError("max_candidates_per_iteration must be positive")


@dataclass(frozen=True, slots=True)
class TuningResult:
    config: ServingConfig
    best: CandidateEvaluation | None
    evaluations: tuple[CandidateEvaluation, ...]
    iterations: int
    converged: bool
    reason: str
    elapsed_ms: float
    sample_count: int


class ConfigurationTuner:
    def __init__(
        self,
        *,
        search_space: SearchSpace,
        objective: ConfigurationObjective,
        model: LatencyGPModel,
        profiler: ProfilerPort,
        config: TuningConfig | None = None,
        clock: ClockPort | None = None,
    ) -> None:
        self._search_space = search_space
        self._objective = objective
        self._model = model
        self._profiler = profiler
        self._config = config or TuningConfig()
        self._clock = clock or SystemClock()

    def optimize(
        self,
        *,
        rate_rps: float,
        timeslot_s: float,
        slo_ms: float,
        next_revision: int,
        fallback: ServingConfig,
    ) -> TuningResult:
        if next_revision <= 0:
            raise ValueError("next_revision must be positive")
        if not isfinite(rate_rps) or rate_rps <= 0:
            raise ValueError("rate_rps must be finite and positive")
        if not isfinite(timeslot_s) or timeslot_s <= 0:
            raise ValueError("timeslot_s must be finite and positive")
        if slo_ms <= 0:
            raise ValueError("slo_ms must be positive")
        started_at_ms = self._clock.now_ms()

        candidates = self._search_space.candidates()
        if not candidates:
            raise ValueError("configuration search space is empty")

        observed = {item.candidate for item in self._model.observations}
        initial = self._search_space.initial_design(
            limit=self._config.initial_points,
            candidates=candidates,
        )
        for candidate in initial:
            if candidate not in observed:
                self._sample(
                    candidate,
                    next_revision=next_revision,
                    slo_ms=slo_ms,
                )
                observed.add(candidate)

        evaluations = self._evaluate_model(
            rate_rps=rate_rps,
            timeslot_s=timeslot_s,
            slo_ms=slo_ms,
        )
        best = self._objective.best(evaluations)
        if best is None:
            best = self._sample_until_feasible(
                candidates,
                observed=observed,
                rate_rps=rate_rps,
                timeslot_s=timeslot_s,
                slo_ms=slo_ms,
                next_revision=next_revision,
            )
            evaluations = self._evaluate_model(
                rate_rps=rate_rps,
                timeslot_s=timeslot_s,
                slo_ms=slo_ms,
            )
            best = self._objective.best(evaluations)

        last_best_key = best.candidate.key if best is not None else None
        unchanged = 0
        iterations = 0
        converged = False
        reason = "max_iterations"

        for _ in range(self._config.max_iterations):
            candidate = self._next_candidate(
                candidates=candidates,
                observed=observed,
                best=best,
                rate_rps=rate_rps,
                timeslot_s=timeslot_s,
                slo_ms=slo_ms,
            )
            if candidate is None:
                reason = "candidates_exhausted"
                break

            self._sample(
                candidate,
                next_revision=next_revision,
                slo_ms=slo_ms,
            )
            observed.add(candidate)
            iterations += 1
            evaluations = self._evaluate_model(
                rate_rps=rate_rps,
                timeslot_s=timeslot_s,
                slo_ms=slo_ms,
            )
            best = self._objective.best(evaluations)

            current_key = best.candidate.key if best is not None else None
            if current_key is not None and current_key == last_best_key:
                unchanged += 1
            else:
                unchanged = 1 if current_key is not None else 0
            last_best_key = current_key
            if unchanged >= self._config.convergence_patience:
                converged = True
                reason = "converged"
                break

        if best is None or best.cost is None:
            return TuningResult(
                config=fallback,
                best=None,
                evaluations=evaluations,
                iterations=iterations,
                converged=False,
                reason="no_feasible_configuration",
                elapsed_ms=max(0, self._clock.now_ms() - started_at_ms),
                sample_count=len(self._model.observations),
            )

        candidate = best.candidate
        return TuningResult(
            config=ServingConfig(
                revision=next_revision,
                batchsize=candidate.batchsize,
                concurrency=candidate.concurrency,
                memory_mb=candidate.memory_mb,
                slo_ms=slo_ms,
            ),
            best=best,
            evaluations=evaluations,
            iterations=iterations,
            converged=converged,
            reason=reason,
            elapsed_ms=max(0, self._clock.now_ms() - started_at_ms),
            sample_count=len(self._model.observations),
        )

    def _sample(
        self,
        candidate: ServingCandidate,
        *,
        next_revision: int,
        slo_ms: float,
    ) -> None:
        config = ServingConfig(
            revision=next_revision,
            batchsize=candidate.batchsize,
            concurrency=candidate.concurrency,
            memory_mb=candidate.memory_mb,
            slo_ms=slo_ms,
        )
        sample = self._profiler.measure(config)
        self._model.add_observation(candidate, sample.latency_ms)

    def _evaluate_model(
        self,
        *,
        rate_rps: float,
        timeslot_s: float,
        slo_ms: float,
    ) -> tuple[CandidateEvaluation, ...]:
        return tuple(
            self._objective.evaluate(
                observation.candidate,
                latency_ms=observation.latency_ms,
                rate_rps=rate_rps,
                timeslot_s=timeslot_s,
                slo_ms=slo_ms,
            )
            for observation in self._model.observations
        )

    def _sample_until_feasible(
        self,
        candidates: tuple[ServingCandidate, ...],
        *,
        observed: set[ServingCandidate],
        rate_rps: float,
        timeslot_s: float,
        slo_ms: float,
        next_revision: int,
    ) -> CandidateEvaluation | None:
        remaining = self._limited_candidates(candidates, observed)
        for candidate in remaining[: self._config.max_iterations]:
            self._sample(
                candidate,
                next_revision=next_revision,
                slo_ms=slo_ms,
            )
            observed.add(candidate)
            evaluation = self._objective.evaluate(
                candidate,
                latency_ms=self._model.observations[-1].latency_ms,
                rate_rps=rate_rps,
                timeslot_s=timeslot_s,
                slo_ms=slo_ms,
            )
            if evaluation.feasible:
                return evaluation
        return None

    def _next_candidate(
        self,
        *,
        candidates: tuple[ServingCandidate, ...],
        observed: set[ServingCandidate],
        best: CandidateEvaluation | None,
        rate_rps: float,
        timeslot_s: float,
        slo_ms: float,
    ) -> ServingCandidate | None:
        remaining = self._limited_candidates(candidates, observed)
        if not remaining:
            return None
        if best is None or best.cost is None:
            return remaining[0]

        scored: list[tuple[float, ServingCandidate]] = []
        for candidate in remaining:
            prediction = self._model.predict(candidate)
            score = constrained_ei(
                candidate=candidate,
                prediction=prediction,
                rate_rps=rate_rps,
                timeslot_s=timeslot_s,
                slo_ms=slo_ms,
                best_cost=best.cost.total_cost,
                config=self._config.acquisition,
            )
            scored.append((score.constrained_ei, candidate))
        scored.sort(key=lambda item: (-item[0], item[1].key))
        return scored[0][1]

    def _limited_candidates(
        self,
        candidates: tuple[ServingCandidate, ...],
        observed: set[ServingCandidate],
    ) -> tuple[ServingCandidate, ...]:
        remaining = [candidate for candidate in candidates if candidate not in observed]
        limit = self._config.max_candidates_per_iteration
        if len(remaining) <= limit:
            return tuple(remaining)
        if limit == 1:
            return (remaining[0],)
        indices = sorted(
            {
                round(index * (len(remaining) - 1) / (limit - 1))
                for index in range(limit)
            }
        )
        return tuple(remaining[index] for index in indices)
