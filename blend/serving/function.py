"""Function-side entry point for executing one batch."""

from __future__ import annotations

from ..contracts import Batch, BatchResult, RequestResult
from .chunking import plan_chunks
from .executor import ChunkExecutionError, execute_chunks
from .workers import WarmModelRuntime


class BatchFunction:
    def __init__(
        self,
        *,
        runtime: WarmModelRuntime,
        timeout_s: float | None = None,
    ) -> None:
        self._runtime = runtime
        self._timeout_s = timeout_s

    def invoke(self, batch: Batch) -> BatchResult:
        if not isinstance(batch, Batch):
            raise TypeError("batch must be a Batch")
        self._runtime.start()
        plan = plan_chunks(
            batch.requests,
            batchsize=batch.batchsize,
            concurrency=batch.concurrency,
        )
        try:
            execution = execute_chunks(
                plan,
                self._runtime.run_chunk,
                max_workers=batch.concurrency,
                timeout_s=self._timeout_s,
                collect_chunk_errors=True,
                cancel_runner=self._runtime.cancel,
            )
        except ChunkExecutionError:
            return BatchResult(
                batch_id=batch.batch_id,
                config_revision=batch.config.revision,
                results=tuple(
                    RequestResult(
                        request_id=request.request_id,
                        status="error",
                        error_code="EXECUTION_FAILED",
                    )
                    for request in batch.requests
                ),
            )

        results: list[RequestResult] = []
        for chunk in execution.chunks:
            if chunk.error_code is not None:
                results.extend(
                    RequestResult(
                        request_id=request_id,
                        status="error",
                        error_code=chunk.error_code,
                    )
                    for request_id in chunk.request_ids
                )
                continue
            results.extend(
                RequestResult(
                    request_id=request_id,
                    status="ok",
                    inference=inference,
                )
                for request_id, inference in zip(
                    chunk.request_ids,
                    chunk.outputs,
                    strict=True,
                )
            )
        return BatchResult(
            batch_id=batch.batch_id,
            config_revision=batch.config.revision,
            results=tuple(results),
        )

    def start(self) -> None:
        self._runtime.start()

    def close(self) -> None:
        self._runtime.close()

    def __enter__(self) -> BatchFunction:
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
