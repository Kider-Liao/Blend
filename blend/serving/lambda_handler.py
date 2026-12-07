"""Lambda entrypoint for production batches and warm-up requests."""

from __future__ import annotations

import base64
import json
import os
from io import BytesIO
from threading import Lock
from typing import Any

from PIL import Image

from ..contracts import Batch, Request, ServingConfig
from ..limits import MAX_WORKER_PROCESSES
from .function import BatchFunction
from .models.onnx import ResNet50Adapter, load_class_labels
from .wire import decode_batch, decode_batch_result, encode_batch_result
from .workers import WarmModelRuntime


def _blank_png() -> bytes:
    output = BytesIO()
    Image.new("RGB", (1, 1), color=(0, 0, 0)).save(output, format="PNG")
    return output.getvalue()


class LambdaFunctionHandler:
    def __init__(
        self,
        *,
        function: BatchFunction,
        warmup_payload: bytes = b"warmup",
        warmup_content_type: str = "text",
    ) -> None:
        self._function = function
        self._warmup_payload = warmup_payload
        self._warmup_content_type = warmup_content_type

    def __call__(self, event: dict[str, Any], context: object = None) -> dict[str, Any]:
        return self.handle(event)

    def handle(self, event: dict[str, Any]) -> dict[str, Any]:
        if event.get("warmup") or event.get("latency_probe"):
            result = self._function.invoke(self._warmup_batch(event))
            return encode_batch_result(result)
        return encode_batch_result(self._function.invoke(decode_batch(event)))

    def _warmup_batch(self, event: dict[str, Any]) -> Batch:
        config = ServingConfig(
            revision=int(event["revision"]),
            batchsize=int(event["batchsize"]),
            concurrency=int(event["concurrency"]),
            memory_mb=int(event.get("memory_mb", 1024)),
            slo_ms=float(event.get("slo_ms", 2000)),
        )
        requests = tuple(
            Request(
                request_id=f"warmup-{index}",
                payload=self._warmup_payload,
                content_type=self._warmup_content_type,
                received_at_ms=0,
            )
            for index in range(config.target_size)
        )
        return Batch(
            batch_id="warmup",
            requests=requests,
            config=config,
            created_at_ms=0,
        )


def build_handler_from_env() -> LambdaFunctionHandler:
    model_kind = os.getenv("BLEND_MODEL_KIND", "resnet50").lower()
    if model_kind == "resnet50":
        model_path = os.environ["BLEND_MODEL_PATH"]
        labels_path = os.environ["BLEND_LABELS_PATH"]
        adapter = ResNet50Adapter(
            model_path=model_path,
            labels=load_class_labels(labels_path),
        )
        warmup_payload = _blank_png()
        warmup_content_type = "image"
    else:
        raise ValueError(f"unsupported BLEND_MODEL_KIND: {model_kind}")
    return LambdaFunctionHandler(
        function=BatchFunction(
            runtime=WarmModelRuntime(
                adapter,
                workers=MAX_WORKER_PROCESSES,
            )
        ),
        warmup_payload=warmup_payload,
        warmup_content_type=warmup_content_type,
    )


_HANDLER: LambdaFunctionHandler | None = None
_HANDLER_LOCK = Lock()


def lambda_handler(event: dict[str, Any], context: object) -> dict[str, Any]:
    global _HANDLER
    with _HANDLER_LOCK:
        if _HANDLER is None:
            _HANDLER = build_handler_from_env()
    return _HANDLER(event, context)
