"""Thread-safe bounded FIFO used by the edge request handler."""

from __future__ import annotations

import time
from collections import deque
from threading import Condition

from ..contracts import Request
from ..errors import BlendError


class QueueClosedError(BlendError):
    """A request was submitted after the queue closed."""


class DuplicateRequestError(BlendError):
    """A request ID is already waiting in the queue."""


class BatchingQueue:
    def __init__(self, capacity: int) -> None:
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        self._capacity = capacity
        self._requests: deque[Request] = deque()
        self._waiting_ids: set[str] = set()
        self._condition = Condition()
        self._closed = False
        self._version = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    def __len__(self) -> int:
        with self._condition:
            return len(self._requests)

    @property
    def version(self) -> int:
        with self._condition:
            return self._version

    def put(self, request: Request, timeout_ms: float | None = None) -> bool:
        """Add a request, blocking for capacity unless a timeout is supplied."""

        if not isinstance(request, Request):
            raise TypeError("request must be a Request")
        if timeout_ms is not None:
            if isinstance(timeout_ms, bool) or timeout_ms < 0:
                raise ValueError("timeout_ms must be non-negative")
            deadline = time.monotonic() + float(timeout_ms) / 1000
        else:
            deadline = None

        with self._condition:
            while len(self._requests) >= self._capacity and not self._closed:
                if deadline is None:
                    self._condition.wait()
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)

            if self._closed:
                raise QueueClosedError("request queue is closed")
            if request.request_id in self._waiting_ids:
                raise DuplicateRequestError(
                    f"request is already queued: {request.request_id}"
                )

            self._requests.append(request)
            self._waiting_ids.add(request.request_id)
            self._version += 1
            self._condition.notify_all()
            return True

    def snapshot(self) -> tuple[Request, ...]:
        with self._condition:
            return tuple(self._requests)

    def take_up_to(self, max_items: int) -> tuple[Request, ...]:
        if type(max_items) is not int or max_items <= 0:
            raise ValueError("max_items must be a positive integer")

        with self._condition:
            count = min(len(self._requests), max_items)
            requests = tuple(self._requests.popleft() for _ in range(count))
            for request in requests:
                self._waiting_ids.remove(request.request_id)
            if count:
                self._version += 1
                self._condition.notify_all()
            return requests

    def drain(self) -> tuple[Request, ...]:
        with self._condition:
            requests = tuple(self._requests)
            self._requests.clear()
            self._waiting_ids.clear()
            self._version += 1
            self._condition.notify_all()
            return requests

    def restore(self, requests: tuple[Request, ...]) -> None:
        """Put failed-dispatch requests back at the front without losing order.

        Restored in-flight requests may temporarily exceed admission capacity so
        a failed invocation never discards accepted input.
        """

        if not requests:
            return
        if not isinstance(requests, tuple) or not all(
            isinstance(request, Request) for request in requests
        ):
            raise TypeError("requests must be a tuple of Request values")

        with self._condition:
            request_ids = [request.request_id for request in requests]
            if len(request_ids) != len(set(request_ids)):
                raise DuplicateRequestError("restored request IDs must be unique")
            if self._waiting_ids.intersection(request_ids):
                raise DuplicateRequestError("request is already queued")
            for request in reversed(requests):
                self._requests.appendleft(request)
                self._waiting_ids.add(request.request_id)
            self._version += 1
            self._condition.notify_all()

    def wait_for_change(self, timeout_ms: float | None = None) -> bool:
        """Wait for a queue mutation or closure; return False on timeout."""

        if timeout_ms is not None:
            if isinstance(timeout_ms, bool) or timeout_ms < 0:
                raise ValueError("timeout_ms must be non-negative")
            timeout_s = float(timeout_ms) / 1000
        else:
            timeout_s = None

        with self._condition:
            if self._closed:
                return False
            changed = self._condition.wait(timeout_s)
            return changed and not self._closed

    def wait_for_change_since(
        self,
        version: int,
        timeout_ms: float | None = None,
    ) -> bool:
        if timeout_ms is not None:
            if isinstance(timeout_ms, bool) or timeout_ms < 0:
                raise ValueError("timeout_ms must be non-negative")
            timeout_s = float(timeout_ms) / 1000
        else:
            timeout_s = None

        with self._condition:
            if self._closed or self._version != version:
                return False
            changed = self._condition.wait(timeout_s)
            return changed and not self._closed

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._version += 1
            self._condition.notify_all()
