"""ONNX Runtime image-classification adapter with ResNet preprocessing."""

from __future__ import annotations

from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Any, Protocol

import numpy as np
from PIL import Image, UnidentifiedImageError

from ...errors import BlendError
from .base import ModelLifecycleError


class ModelInputError(BlendError):
    """Payloads could not be converted into model inputs."""


class _Input(Protocol):
    name: str


class OnnxSession(Protocol):
    def get_inputs(self) -> list[_Input]: ...

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, np.ndarray],
    ) -> list[np.ndarray]: ...


def load_class_labels(path: Path | str) -> tuple[str, ...]:
    source = Path(path)
    if source.suffix.lower() == ".json":
        import json

        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, list) or not all(
            isinstance(item, str) for item in payload
        ):
            raise ValueError("JSON labels must be a list of strings")
        return tuple(payload)
    labels = tuple(
        line.strip()
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if not labels:
        raise ValueError("label file is empty")
    return labels


def preprocess_imagenet_images(payloads: tuple[bytes, ...]) -> np.ndarray:
    if not payloads:
        raise ModelInputError("at least one image payload is required")
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    tensors: list[np.ndarray] = []
    for payload in payloads:
        try:
            with Image.open(BytesIO(payload)) as image:
                image = image.convert("RGB")
                width, height = image.size
                scale = 256 / min(width, height)
                resized = image.resize(
                    (round(width * scale), round(height * scale)),
                    Image.Resampling.BILINEAR,
                )
                left = (resized.width - 224) // 2
                top = (resized.height - 224) // 2
                cropped = resized.crop((left, top, left + 224, top + 224))
                array = np.asarray(cropped, dtype=np.float32) / 255
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ModelInputError(f"invalid image payload: {exc}") from exc
        normalized = (array - mean) / std
        tensors.append(np.transpose(normalized, (2, 0, 1)))
    return np.stack(tensors, axis=0).astype(np.float32, copy=False)


def _default_session_factory(path: Path) -> OnnxSession:
    try:
        import onnxruntime
    except ImportError as exc:
        raise ModelLifecycleError(
            "onnxruntime is not installed; install requirements.txt"
        ) from exc
    return onnxruntime.InferenceSession(
        str(path),
        providers=["CPUExecutionProvider"],
    )


class ResNet50Adapter:
    name = "resnet50"

    def __init__(
        self,
        *,
        model_path: Path | str,
        labels: tuple[str, ...],
        session_factory: Callable[[Path], OnnxSession] | None = None,
        input_name: str | None = None,
    ) -> None:
        if not labels:
            raise ValueError("labels must be non-empty")
        self._model_path = Path(model_path)
        self._labels = labels
        self._session_factory = session_factory or _default_session_factory
        self._input_name = input_name
        self._session: OnnxSession | None = None
        self._lock = Lock()

    def load(self) -> None:
        with self._lock:
            if self._session is None:
                self._session = self._session_factory(self._model_path)
                if self._input_name is None:
                    inputs = self._session.get_inputs()
                    if not inputs:
                        raise ModelLifecycleError("ONNX model has no inputs")
                    self._input_name = inputs[0].name

    def preprocess(self, payloads: tuple[bytes, ...]) -> np.ndarray:
        if self._session is None:
            raise ModelLifecycleError("model must be loaded before preprocess")
        return preprocess_imagenet_images(payloads)

    def infer(self, model_input: np.ndarray) -> np.ndarray:
        if self._session is None:
            raise ModelLifecycleError("model must be loaded before infer")
        assert self._input_name is not None
        with self._lock:
            output = self._session.run(None, {self._input_name: model_input})
        if not output:
            raise ModelLifecycleError("ONNX model returned no outputs")
        return output[0]

    def postprocess(self, model_output: np.ndarray) -> tuple[object, ...]:
        if self._session is None:
            raise ModelLifecycleError("model must be loaded before postprocess")
        if model_output.ndim < 2:
            raise ModelInputError("model output must have a batch dimension")
        class_ids = np.argmax(model_output, axis=1)
        results: list[object] = []
        for class_id in class_ids.tolist():
            if not 0 <= class_id < len(self._labels):
                raise ModelInputError(f"class ID is out of range: {class_id}")
            results.append(self._labels[class_id])
        return tuple(results)

    def close(self) -> None:
        with self._lock:
            self._session = None
