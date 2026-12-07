"""Atomic JSON persistence for the current configuration revision."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from threading import RLock

from ..contracts import ServingConfig


class JsonConfigStore:
    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)
        self._lock = RLock()

    def load_latest(self) -> ServingConfig | None:
        with self._lock:
            if not self._path.exists():
                return None
            payload = json.loads(self._path.read_text(encoding="utf-8"))
            if payload.get("version") != 1:
                raise ValueError("unsupported configuration store version")
            config = payload.get("config")
            if not isinstance(config, dict):
                raise ValueError("configuration store is missing config")
            return ServingConfig(
                revision=int(config["revision"]),
                batchsize=int(config["batchsize"]),
                concurrency=int(config["concurrency"]),
                memory_mb=int(config["memory_mb"]),
                slo_ms=float(config["slo_ms"]),
            )

    def save(self, config: ServingConfig) -> None:
        with self._lock:
            existing = self.load_latest()
            if existing is not None and config.revision <= existing.revision:
                raise ValueError("configuration revision must increase")

            self._path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self._path.with_name(
                f".{self._path.name}.tmp-{uuid.uuid4().hex}"
            )
            payload = {
                "version": 1,
                "config": {
                    "revision": config.revision,
                    "batchsize": config.batchsize,
                    "concurrency": config.concurrency,
                    "memory_mb": config.memory_mb,
                    "slo_ms": config.slo_ms,
                },
            }
            try:
                temporary.write_text(
                    json.dumps(payload, sort_keys=True, indent=2),
                    encoding="utf-8",
                )
                temporary.replace(self._path)
            finally:
                if temporary.exists():
                    temporary.unlink()
