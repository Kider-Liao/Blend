"""Model lifecycle protocol."""

from __future__ import annotations

from typing import Protocol, TypeVar, runtime_checkable

from ...errors import BlendError

ModelInput = TypeVar("ModelInput")
ModelOutput = TypeVar("ModelOutput")


class ModelLifecycleError(BlendError):
    """A model method was called outside its valid lifecycle."""


@runtime_checkable
class ModelAdapter(Protocol[ModelInput, ModelOutput]):
    @property
    def name(self) -> str: ...

    def load(self) -> None: ...

    def preprocess(self, payloads: tuple[bytes, ...]) -> ModelInput: ...

    def infer(self, model_input: ModelInput) -> ModelOutput: ...

    def postprocess(self, model_output: ModelOutput) -> tuple[object, ...]: ...

    def close(self) -> None: ...
