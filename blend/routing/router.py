"""Thread-safe current route snapshot."""

from __future__ import annotations

from threading import Lock

from ..contracts import RouteRevision
from ..errors import BlendError


class RouteRevisionError(BlendError):
    """A route update would violate revision ordering."""


class AtomicRouter:
    def __init__(self, initial: RouteRevision) -> None:
        self._current = initial
        self._lock = Lock()

    def current(self) -> RouteRevision:
        with self._lock:
            return self._current

    def update(self, route: RouteRevision) -> None:
        with self._lock:
            if route.config.revision <= self._current.config.revision:
                raise RouteRevisionError(
                    "new route revision must be greater than the current revision"
                )
            self._current = route

    def restore(self, route: RouteRevision) -> None:
        """Restore a last-known-good route during switch rollback."""

        with self._lock:
            if route.config.revision > self._current.config.revision:
                raise RouteRevisionError("cannot restore a newer route revision")
            self._current = route
