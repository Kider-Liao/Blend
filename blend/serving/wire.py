"""JSON wire encoding for serverless batch invocation."""

from __future__ import annotations

import base64
from collections.abc import Mapping
from typing import Any

from ..contracts import (
    Batch,
    BatchResult,
    Request,
    RequestResult,
    ServingConfig,
)


def encode_batch(batch: Batch) -> dict[str, Any]:
    return {
        "batch_id": batch.batch_id,
        "created_at_ms": batch.created_at_ms,
        "config": {
            "revision": batch.config.revision,
            "batchsize": batch.config.batchsize,
            "concurrency": batch.config.concurrency,
            "memory_mb": batch.config.memory_mb,
            "slo_ms": batch.config.slo_ms,
        },
        "requests": [
            {
                "request_id": request.request_id,
                "payload": base64.b64encode(request.payload).decode("ascii"),
                "content_type": request.content_type,
                "received_at_ms": request.received_at_ms,
            }
            for request in batch.requests
        ],
    }


def decode_batch(payload: Mapping[str, Any]) -> Batch:
    config_data = payload["config"]
    request_data = payload["requests"]
    if not isinstance(config_data, Mapping):
        raise ValueError("batch config must be an object")
    if not isinstance(request_data, list):
        raise ValueError("batch requests must be a list")
    config = ServingConfig(
        revision=int(config_data["revision"]),
        batchsize=int(config_data["batchsize"]),
        concurrency=int(config_data["concurrency"]),
        memory_mb=int(config_data["memory_mb"]),
        slo_ms=float(config_data["slo_ms"]),
    )
    requests = tuple(
        Request(
            request_id=str(item["request_id"]),
            payload=base64.b64decode(str(item["payload"]), validate=True),
            content_type=str(item["content_type"]),
            received_at_ms=float(item["received_at_ms"]),
        )
        for item in request_data
        if isinstance(item, Mapping)
    )
    if len(requests) != len(request_data):
        raise ValueError("each request must be an object")
    return Batch(
        batch_id=str(payload["batch_id"]),
        requests=requests,
        config=config,
        created_at_ms=float(payload["created_at_ms"]),
    )


def encode_batch_result(result: BatchResult) -> dict[str, Any]:
    return {
        "batch_id": result.batch_id,
        "config_revision": result.config_revision,
        "results": [
            {
                "request_id": item.request_id,
                "status": item.status,
                "inference": item.inference,
                "error_code": item.error_code,
            }
            for item in result.results
        ],
    }


def decode_batch_result(payload: Mapping[str, Any]) -> BatchResult:
    result_data = payload["results"]
    if not isinstance(result_data, list):
        raise ValueError("batch result items must be a list")
    results = tuple(
        RequestResult(
            request_id=str(item["request_id"]),
            status=str(item["status"]),
            inference=item.get("inference"),
            error_code=item.get("error_code"),
        )
        for item in result_data
        if isinstance(item, Mapping)
    )
    if len(results) != len(result_data):
        raise ValueError("each result must be an object")
    return BatchResult(
        batch_id=str(payload["batch_id"]),
        config_revision=int(payload["config_revision"]),
        results=results,
    )
