"""Pruned configuration candidates for Blend tuning."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

from ..limits import MAX_WORKER_PROCESSES


@dataclass(frozen=True, slots=True)
class ServingCandidate:
    batchsize: int
    concurrency: int
    memory_mb: int

    @property
    def target_batch(self) -> int:
        return self.batchsize * self.concurrency

    @property
    def key(self) -> tuple[int, int, int]:
        return (self.batchsize, self.concurrency, self.memory_mb)


@dataclass(frozen=True, slots=True)
class ProviderPolicy:
    memory_min_mb: int = 128
    memory_max_mb: int = 10240
    memory_quantum_mb: int = 64
    memory_per_vcpu_mb: int = 1769
    max_vcpus: int = MAX_WORKER_PROCESSES
    model_memory_mb: int = 256
    request_memory_mb: int = 1
    max_batchsize_per_chunk: int = 16
    max_total_batch: int = 128

    def __post_init__(self) -> None:
        positive = {
            "memory_min_mb": self.memory_min_mb,
            "memory_max_mb": self.memory_max_mb,
            "memory_quantum_mb": self.memory_quantum_mb,
            "memory_per_vcpu_mb": self.memory_per_vcpu_mb,
            "max_vcpus": self.max_vcpus,
            "model_memory_mb": self.model_memory_mb,
            "request_memory_mb": self.request_memory_mb,
            "max_batchsize_per_chunk": self.max_batchsize_per_chunk,
            "max_total_batch": self.max_total_batch,
        }
        if any(type(value) is not int or value <= 0 for value in positive.values()):
            raise ValueError("provider policy values must be positive integers")
        if self.memory_min_mb > self.memory_max_mb:
            raise ValueError("memory_min_mb must not exceed memory_max_mb")
        if self.max_vcpus > MAX_WORKER_PROCESSES:
            raise ValueError(
                f"max_vcpus must not exceed {MAX_WORKER_PROCESSES}"
            )

    def required_memory_mb(self, total_batch: int) -> int:
        if type(total_batch) is not int or total_batch <= 0:
            raise ValueError("total_batch must be a positive integer")
        return self.model_memory_mb + total_batch * self.request_memory_mb

    def cpu_cores_for_memory(self, memory_mb: int) -> int:
        if type(memory_mb) is not int or memory_mb <= 0:
            raise ValueError("memory_mb must be a positive integer")
        cores = max(1, int(memory_mb / self.memory_per_vcpu_mb + 0.5))
        return min(
            self.max_vcpus,
            cores,
        )


class SearchSpace:
    def __init__(self, policy: ProviderPolicy | None = None) -> None:
        self._policy = policy or ProviderPolicy()

    @property
    def policy(self) -> ProviderPolicy:
        return self._policy

    def candidates(self) -> tuple[ServingCandidate, ...]:
        policy = self._policy
        first_memory = (
            ceil(policy.memory_min_mb / policy.memory_quantum_mb)
            * policy.memory_quantum_mb
        )
        candidates: list[ServingCandidate] = []
        for memory_mb in range(
            first_memory,
            policy.memory_max_mb + 1,
            policy.memory_quantum_mb,
        ):
            max_chunks = policy.cpu_cores_for_memory(memory_mb)
            for concurrency in range(1, max_chunks + 1):
                for batchsize in range(1, policy.max_batchsize_per_chunk + 1):
                    total_batch = batchsize * concurrency
                    if total_batch > policy.max_total_batch:
                        continue
                    if memory_mb < policy.required_memory_mb(total_batch):
                        continue
                    candidates.append(
                        ServingCandidate(
                            batchsize=batchsize,
                            concurrency=concurrency,
                            memory_mb=memory_mb,
                        )
                    )
        return tuple(sorted(candidates, key=lambda item: item.key))

    def initial_design(
        self,
        limit: int = 24,
        candidates: tuple[ServingCandidate, ...] | None = None,
    ) -> tuple[ServingCandidate, ...]:
        """Select candidates while covering every available concurrency level."""

        if type(limit) is not int or limit <= 0:
            raise ValueError("limit must be a positive integer")
        pool = candidates or self.candidates()
        if not pool:
            return ()

        by_concurrency: dict[int, list[ServingCandidate]] = {}
        for candidate in pool:
            by_concurrency.setdefault(candidate.concurrency, []).append(candidate)

        concurrency_levels = sorted(by_concurrency)
        target = max(limit, len(concurrency_levels))
        ordered_by_concurrency = {
            concurrency: self._initial_candidate_order(
                by_concurrency[concurrency]
            )
            for concurrency in concurrency_levels
        }
        selected: list[ServingCandidate] = []
        seen: set[tuple[int, int, int]] = set()
        depth = 0
        while len(selected) < target:
            added = False
            for concurrency in concurrency_levels:
                ordered = ordered_by_concurrency[concurrency]
                if depth >= len(ordered):
                    continue
                candidate = ordered[depth]
                if candidate.key not in seen:
                    selected.append(candidate)
                    seen.add(candidate.key)
                    added = True
                if len(selected) >= target:
                    break
            if not added:
                break
            depth += 1

        if len(selected) < target:
            for candidate in pool:
                if candidate.key in seen:
                    continue
                selected.append(candidate)
                seen.add(candidate.key)
                if len(selected) >= target:
                    break
        return tuple(selected)

    @staticmethod
    def _initial_candidate_order(
        candidates: list[ServingCandidate],
    ) -> tuple[ServingCandidate, ...]:
        ordered = sorted(candidates, key=lambda item: item.key)
        indices = [
            len(ordered) // 2,
            min(range(len(ordered)), key=lambda index: ordered[index].memory_mb),
            max(range(len(ordered)), key=lambda index: ordered[index].memory_mb),
            min(range(len(ordered)), key=lambda index: ordered[index].batchsize),
            max(range(len(ordered)), key=lambda index: ordered[index].batchsize),
            len(ordered) // 4,
            3 * len(ordered) // 4,
        ]
        seen_indices: set[int] = set()
        result: list[ServingCandidate] = []
        for index in indices:
            if index not in seen_indices:
                result.append(ordered[index])
                seen_indices.add(index)
        for index, candidate in enumerate(ordered):
            if index not in seen_indices:
                result.append(candidate)
                seen_indices.add(index)
        return tuple(result)
