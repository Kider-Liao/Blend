"""Persistent forked workers sharing one preloaded model instance."""

from __future__ import annotations

import multiprocessing
import uuid
from threading import RLock

from ..limits import MAX_WORKER_PROCESSES
from .chunking import Chunk
from .models.base import ModelAdapter

_PROCESS_ADAPTERS: dict[str, ModelAdapter[object, object]] = {}


def _run_chunk_worker(runtime_id: str, chunk: Chunk) -> tuple[object, ...]:
    adapter = _PROCESS_ADAPTERS.get(runtime_id)
    if adapter is None:
        raise RuntimeError("worker model was not inherited from the parent process")
    model_input = adapter.preprocess(
        tuple(request.payload for request in chunk.requests)
    )
    model_output = adapter.infer(model_input)
    return adapter.postprocess(model_output)


class WarmModelRuntime:
    """Fork persistent workers after loading a model once in the parent."""

    def __init__(
        self,
        adapter: ModelAdapter[object, object],
        workers: int = MAX_WORKER_PROCESSES,
    ) -> None:
        if workers <= 0:
            raise ValueError("workers must be positive")
        self._adapter = adapter
        self._workers = workers
        self._runtime_id = uuid.uuid4().hex
        self._pool: multiprocessing.pool.Pool | None = None
        self._lock = RLock()

    @property
    def started(self) -> bool:
        return self._pool is not None

    @property
    def load_count(self) -> int:
        return int(getattr(self._adapter, "load_count", 0))

    def start(self) -> None:
        with self._lock:
            if self._pool is not None:
                return
            self._adapter.load()
            _PROCESS_ADAPTERS[self._runtime_id] = self._adapter
            context = multiprocessing.get_context("fork")
            self._pool = context.Pool(processes=self._workers)

    def run_chunk(self, chunk: Chunk) -> tuple[object, ...]:
        self.start()
        with self._lock:
            pool = self._pool
        if pool is None:
            raise RuntimeError("model runtime was closed")
        result = pool.apply_async(_run_chunk_worker, (self._runtime_id, chunk))
        return result.get()

    def cancel(self) -> None:
        """Terminate active workers so timed-out chunk work cannot continue."""

        with self._lock:
            pool = self._pool
            self._pool = None
            if pool is not None:
                pool.terminate()
                pool.join()

    def close(self) -> None:
        with self._lock:
            pool = self._pool
            self._pool = None
            if pool is not None:
                pool.close()
                pool.join()
            _PROCESS_ADAPTERS.pop(self._runtime_id, None)
            self._adapter.close()

    def __enter__(self) -> WarmModelRuntime:
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
