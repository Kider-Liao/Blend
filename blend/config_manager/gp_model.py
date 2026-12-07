"""Reusable Gaussian-process model for serving latency."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.preprocessing import StandardScaler

from .search_space import ServingCandidate


@dataclass(frozen=True, slots=True)
class LatencyObservation:
    candidate: ServingCandidate
    latency_ms: float

    def __post_init__(self) -> None:
        if not isfinite(self.latency_ms) or self.latency_ms < 0:
            raise ValueError("latency_ms must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class LatencyPrediction:
    mean_ms: float
    std_ms: float


class LatencyGPModel:
    def __init__(self, *, random_state: int = 0) -> None:
        self._random_state = random_state
        self._observations: list[LatencyObservation] = []
        self._scaler = StandardScaler()
        self._gp = self._new_gp()
        self._fitted = False

    @property
    def observations(self) -> tuple[LatencyObservation, ...]:
        return tuple(self._observations)

    def _new_gp(self) -> GaussianProcessRegressor:
        return GaussianProcessRegressor(
            kernel=Matern(nu=2.5),
            alpha=1e-6,
            normalize_y=True,
            n_restarts_optimizer=0,
            random_state=self._random_state,
        )

    def add_observation(
        self,
        candidate: ServingCandidate,
        latency_ms: float,
    ) -> None:
        if any(item.candidate == candidate for item in self._observations):
            raise ValueError("candidate already exists in the latency model")
        self._observations.append(
            LatencyObservation(candidate=candidate, latency_ms=latency_ms)
        )
        self._fitted = False

    def fit(self) -> None:
        if not self._observations:
            raise ValueError("cannot fit a latency model without observations")
        features = np.asarray(
            [
                [
                    item.candidate.batchsize,
                    item.candidate.concurrency,
                    item.candidate.memory_mb,
                ]
                for item in self._observations
            ],
            dtype=float,
        )
        values = np.asarray(
            [item.latency_ms for item in self._observations],
            dtype=float,
        )
        self._scaler = StandardScaler().fit(features)
        self._gp = self._new_gp()
        self._gp.fit(self._scaler.transform(features), values)
        self._fitted = True

    def predict(self, candidate: ServingCandidate) -> LatencyPrediction:
        if not self._fitted:
            self.fit()
        feature = self._scaler.transform(
            np.asarray(
                [[candidate.batchsize, candidate.concurrency, candidate.memory_mb]],
                dtype=float,
            )
        )
        mean, std = self._gp.predict(feature, return_std=True)
        return LatencyPrediction(
            mean_ms=max(0.0, float(mean[0])),
            std_ms=max(0.0, float(std[0])),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "version": 1,
            "random_state": self._random_state,
            "observations": [
                {
                    **asdict(item.candidate),
                    "latency_ms": item.latency_ms,
                }
                for item in self._observations
            ],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> LatencyGPModel:
        if payload.get("version") != 1:
            raise ValueError("unsupported latency model checkpoint version")
        model = cls(random_state=int(payload.get("random_state", 0)))
        observations = payload.get("observations", [])
        if not isinstance(observations, list):
            raise ValueError("observations must be a list")
        for item in observations:
            if not isinstance(item, dict):
                raise ValueError("each observation must be an object")
            model.add_observation(
                ServingCandidate(
                    batchsize=int(item["batchsize"]),
                    concurrency=int(item["concurrency"]),
                    memory_mb=int(item["memory_mb"]),
                ),
                float(item["latency_ms"]),
            )
        return model

    def save(self, path: Path | str) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(
            f".{destination.name}.tmp-{uuid.uuid4().hex}"
        )
        try:
            temporary.write_text(
                json.dumps(self.to_dict(), sort_keys=True, indent=2),
                encoding="utf-8",
            )
            temporary.replace(destination)
        finally:
            if temporary.exists():
                temporary.unlink()

    @classmethod
    def load(cls, path: Path | str) -> LatencyGPModel:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("latency model checkpoint must be an object")
        return cls.from_dict(payload)
