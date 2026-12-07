"""Explicit live-switch state transitions."""

from __future__ import annotations

from enum import Enum
from threading import Lock

from ..errors import BlendError


class SwitchState(str, Enum):
    IDLE = "idle"
    PROVISIONING = "provisioning"
    WARMING = "warming"
    READY = "ready"
    REDIRECTING = "redirecting"
    DRAINING = "draining"
    COMPLETED = "completed"
    ROLLING_BACK = "rolling_back"
    ROLLED_BACK = "rolled_back"
    FAILED = "failed"


class SwitchStateError(BlendError):
    """An invalid live-switch transition was requested."""


_TRANSITIONS: dict[SwitchState, set[SwitchState]] = {
    SwitchState.IDLE: {SwitchState.PROVISIONING},
    SwitchState.PROVISIONING: {
        SwitchState.WARMING,
        SwitchState.ROLLING_BACK,
    },
    SwitchState.WARMING: {SwitchState.READY, SwitchState.ROLLING_BACK},
    SwitchState.READY: {
        SwitchState.REDIRECTING,
        SwitchState.ROLLING_BACK,
    },
    SwitchState.REDIRECTING: {
        SwitchState.DRAINING,
        SwitchState.ROLLING_BACK,
    },
    SwitchState.DRAINING: {SwitchState.COMPLETED, SwitchState.FAILED},
    SwitchState.ROLLING_BACK: {
        SwitchState.ROLLED_BACK,
        SwitchState.FAILED,
    },
    SwitchState.COMPLETED: {SwitchState.IDLE},
    SwitchState.ROLLED_BACK: {SwitchState.IDLE},
    SwitchState.FAILED: {SwitchState.IDLE},
}


class SwitchStateMachine:
    def __init__(self) -> None:
        self._state = SwitchState.IDLE
        self._lock = Lock()

    @property
    def state(self) -> SwitchState:
        with self._lock:
            return self._state

    def transition(self, new_state: SwitchState) -> None:
        with self._lock:
            if new_state not in _TRANSITIONS[self._state]:
                raise SwitchStateError(
                    f"cannot transition from {self._state.value} "
                    f"to {new_state.value}"
                )
            self._state = new_state

    def reset(self) -> None:
        with self._lock:
            if self._state not in {
                SwitchState.IDLE,
                SwitchState.COMPLETED,
                SwitchState.ROLLED_BACK,
                SwitchState.FAILED,
            }:
                raise SwitchStateError(
                    f"cannot reset an active switch from {self._state.value}"
                )
            self._state = SwitchState.IDLE
