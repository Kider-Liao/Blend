"""Online Bayesian change-point detection for inter-arrival times."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log, log1p
from typing import Protocol

import numpy as np
from scipy.special import logsumexp


@dataclass(frozen=True, slots=True)
class ChangePointDecision:
    observation_count: int
    run_length: int
    change_probability: float
    changed: bool
    observed_at_ms: float


class ChangePointDetector(Protocol):
    def observe_interarrival(
        self,
        interval_s: float,
        observed_at_ms: float,
    ) -> ChangePointDecision: ...

    def reset(self) -> None: ...


@dataclass(frozen=True, slots=True)
class CPDConfig:
    alpha0: float = 1.0
    beta0: float = 1.0
    hazard_rate: float = 100.0
    change_threshold: float = 0.5
    cooldown_observations: int = 5
    max_run_length: int = 1000
    min_stable_run_length: int = 10
    run_length_drop_ratio: float = 0.5

    def __post_init__(self) -> None:
        if self.alpha0 <= 0 or self.beta0 <= 0:
            raise ValueError("Gamma prior parameters must be positive")
        if self.hazard_rate <= 1:
            raise ValueError("hazard_rate must be greater than one")
        if not 0 < self.change_threshold <= 1:
            raise ValueError("change_threshold must be in (0, 1]")
        if self.cooldown_observations < 0:
            raise ValueError("cooldown_observations must be non-negative")
        if self.max_run_length <= 0:
            raise ValueError("max_run_length must be positive")
        if self.min_stable_run_length < 2:
            raise ValueError("min_stable_run_length must be at least two")
        if not 0 < self.run_length_drop_ratio < 1:
            raise ValueError("run_length_drop_ratio must be in (0, 1)")


class BayesianIntervalChangePointDetector:
    """Bayesian online change-point detector with a Gamma arrival model."""

    def __init__(self, config: CPDConfig | None = None) -> None:
        self._config = config or CPDConfig()
        self.reset()

    def reset(self) -> None:
        self._log_run_probabilities = np.zeros(1, dtype=float)
        self._alpha = np.array([self._config.alpha0], dtype=float)
        self._beta = np.array([self._config.beta0], dtype=float)
        self._observation_count = 0
        self._last_change_observation = -self._config.cooldown_observations
        self._previous_run_length = 0

    def observe_interarrival(
        self,
        interval_s: float,
        observed_at_ms: float,
    ) -> ChangePointDecision:
        if (
            isinstance(interval_s, bool)
            or not isinstance(interval_s, (int, float))
            or not isfinite(float(interval_s))
            or interval_s <= 0
        ):
            raise ValueError("interval_s must be finite and positive")
        if (
            isinstance(observed_at_ms, bool)
            or not isinstance(observed_at_ms, (int, float))
            or not isfinite(float(observed_at_ms))
            or observed_at_ms < 0
        ):
            raise ValueError("observed_at_ms must be finite and non-negative")

        value = float(interval_s)
        log_hazard = -log(self._config.hazard_rate)
        log_survival = log1p(-1 / self._config.hazard_rate)
        log_predictive = (
            np.log(self._alpha)
            + self._alpha * np.log(self._beta)
            - (self._alpha + 1) * np.log(self._beta + value)
        )
        log_joint = self._log_run_probabilities + log_predictive

        log_change = log_hazard + logsumexp(log_joint)
        log_growth = log_survival + log_joint
        log_new_probabilities = np.concatenate(([log_change], log_growth))
        log_new_probabilities -= logsumexp(log_new_probabilities)

        self._alpha = np.concatenate(
            ([self._config.alpha0 + 1], self._alpha + 1)
        )
        self._beta = np.concatenate(([self._config.beta0 + value], self._beta + value))
        self._log_run_probabilities = log_new_probabilities
        self._observation_count += 1

        if len(self._alpha) > self._config.max_run_length + 1:
            self._alpha = self._alpha[-self._config.max_run_length - 1 :]
            self._beta = self._beta[-self._config.max_run_length - 1 :]
            self._log_run_probabilities = self._log_run_probabilities[
                -self._config.max_run_length - 1 :
            ]
            self._log_run_probabilities -= logsumexp(self._log_run_probabilities)

        change_probability = float(np.exp(self._log_run_probabilities[0]))
        run_length = int(np.argmax(self._log_run_probabilities))
        run_length_collapsed = (
            self._previous_run_length >= self._config.min_stable_run_length
            and run_length
            <= self._previous_run_length * self._config.run_length_drop_ratio
        )
        cooldown_elapsed = (
            self._observation_count - self._last_change_observation
            > self._config.cooldown_observations
        )
        changed = (
            (
                change_probability >= self._config.change_threshold
                or run_length_collapsed
            )
            and cooldown_elapsed
        )
        if changed:
            self._last_change_observation = self._observation_count
        self._previous_run_length = run_length

        return ChangePointDecision(
            observation_count=self._observation_count,
            run_length=run_length,
            change_probability=change_probability,
            changed=changed,
            observed_at_ms=float(observed_at_ms),
        )
