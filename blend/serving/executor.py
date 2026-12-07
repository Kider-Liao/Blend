"""Run planned chunks concurrently and restore request order."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError, as_completed
from dataclasses import dataclass
from time import perf_counter
from typing import Callable, Protocol

from ..errors import BlendError
from .chunking import Chunk, ChunkPlan


class ChunkExecutionError(BlendError):
    """A chunk failed or returned an invalid result."""


class ChunkRunner(Protocol):
    def __call__(self, chunk: Chunk) -> tuple[object, ...]: ...


@dataclass(frozen=True, slots=True)
class ChunkResult:
    chunk_index: int
    request_ids: tuple[str, ...]
    outputs: tuple[object, ...]
    error_code: str | None = None


@dataclass(frozen=True, slots=True)
class ChunkExecutionResult:
    chunks: tuple[ChunkResult, ...]
    elapsed_ms: float

    @property
    def outputs(self) -> tuple[object, ...]:
        return tuple(output for chunk in self.chunks for output in chunk.outputs)

    @property
    def request_ids(self) -> tuple[str, ...]:
        return tuple(
            request_id for chunk in self.chunks for request_id in chunk.request_ids
        )


def execute_chunks(
    plan: ChunkPlan,
    runner: ChunkRunner,
    *,
    max_workers: int | None = None,
    timeout_s: float | None = None,
    collect_chunk_errors: bool = False,
    cancel_runner: Callable[[], None] | None = None,
) -> ChunkExecutionResult:
    if not plan.chunks:
        raise ValueError("chunk plan is empty")
    workers = max_workers or len(plan.chunks)
    if workers <= 0:
        raise ValueError("max_workers must be positive")
    if timeout_s is not None and timeout_s <= 0:
        raise ValueError("timeout_s must be positive")

    started = perf_counter()
    results: dict[int, ChunkResult] = {}
    failed = False
    executor = ThreadPoolExecutor(max_workers=min(workers, len(plan.chunks)))
    futures = {
        executor.submit(runner, chunk): chunk
        for chunk in plan.chunks
    }
    try:
        try:
            completed = as_completed(futures, timeout=timeout_s)
            for future in completed:
                chunk = futures[future]
                try:
                    outputs = future.result()
                except Exception as exc:
                    if collect_chunk_errors:
                        results[chunk.index] = ChunkResult(
                            chunk_index=chunk.index,
                            request_ids=tuple(
                                request.request_id for request in chunk.requests
                            ),
                            outputs=(),
                            error_code="CHUNK_EXECUTION_FAILED",
                        )
                        continue
                    raise ChunkExecutionError(
                        f"chunk {chunk.index} failed: {exc}"
                    ) from exc
                if (
                    not isinstance(outputs, tuple)
                    or len(outputs) != chunk.size
                ):
                    if collect_chunk_errors:
                        results[chunk.index] = ChunkResult(
                            chunk_index=chunk.index,
                            request_ids=tuple(
                                request.request_id for request in chunk.requests
                            ),
                            outputs=(),
                            error_code="CHUNK_OUTPUT_MISMATCH",
                        )
                        continue
                    raise ChunkExecutionError(
                        f"chunk {chunk.index} returned {len(outputs)} outputs "
                        f"for {chunk.size} requests"
                    )
                results[chunk.index] = ChunkResult(
                    chunk_index=chunk.index,
                    request_ids=tuple(
                        request.request_id for request in chunk.requests
                    ),
                    outputs=outputs,
                )
        except TimeoutError as exc:
            failed = True
            raise ChunkExecutionError("chunk execution timed out") from exc
        except Exception:
            failed = True
            raise
    finally:
        for future in futures:
            future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        if failed and cancel_runner is not None:
            cancel_runner()

    ordered = tuple(results[index] for index in sorted(results))
    if len(ordered) != len(plan.chunks):
        raise ChunkExecutionError("executor did not return every chunk")
    return ChunkExecutionResult(
        chunks=ordered,
        elapsed_ms=(perf_counter() - started) * 1000,
    )
