"""Balanced request chunk planning for one function invocation."""

from __future__ import annotations

from dataclasses import dataclass

from ..contracts import Request
from ..errors import ContractError


@dataclass(frozen=True, slots=True)
class Chunk:
    index: int
    requests: tuple[Request, ...]

    @property
    def size(self) -> int:
        return len(self.requests)


@dataclass(frozen=True, slots=True)
class ChunkPlan:
    chunks: tuple[Chunk, ...]
    batchsize: int
    concurrency: int

    @property
    def request_count(self) -> int:
        return sum(chunk.size for chunk in self.chunks)


def plan_chunks(
    requests: tuple[Request, ...],
    *,
    batchsize: int,
    concurrency: int,
) -> ChunkPlan:
    if not isinstance(requests, tuple) or not requests:
        raise ContractError("requests must be a non-empty tuple")
    if not all(isinstance(request, Request) for request in requests):
        raise ContractError("requests must contain only Request values")
    if type(batchsize) is not int or batchsize <= 0:
        raise ContractError("batchsize must be a positive integer")
    if type(concurrency) is not int or concurrency <= 0:
        raise ContractError("concurrency must be a positive integer")
    if len(requests) > batchsize * concurrency:
        raise ContractError("request count exceeds batchsize * concurrency")

    request_ids = [request.request_id for request in requests]
    if len(request_ids) != len(set(request_ids)):
        raise ContractError("request IDs must be unique")

    active_chunks = min(concurrency, len(requests))
    base, remainder = divmod(len(requests), active_chunks)
    sizes = [base + 1] * remainder + [base] * (active_chunks - remainder)

    chunks: list[Chunk] = []
    offset = 0
    for index, size in enumerate(sizes):
        chunks.append(
            Chunk(
                index=index,
                requests=requests[offset : offset + size],
            )
        )
        offset += size

    return ChunkPlan(
        chunks=tuple(chunks),
        batchsize=batchsize,
        concurrency=concurrency,
    )
