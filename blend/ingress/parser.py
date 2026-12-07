"""Convert direct JSON or API Gateway events into domain requests."""

from __future__ import annotations

import base64
import binascii
import json
import uuid
from collections.abc import Callable, Mapping
from math import isfinite
from typing import Any

from ..contracts import InboundBatch, Request
from ..errors import ContractError, IngressError
from ..ports import ClockPort


def _default_id() -> str:
    return uuid.uuid4().hex


class IngressParser:
    def __init__(
        self,
        clock: ClockPort,
        *,
        id_factory: Callable[[], str] = _default_id,
        require_request_arrivals: bool = False,
    ) -> None:
        if not isinstance(require_request_arrivals, bool):
            raise ValueError("require_request_arrivals must be a boolean")
        self._clock = clock
        self._id_factory = id_factory
        self._require_request_arrivals = require_request_arrivals

    def parse_event(self, event: Mapping[str, Any]) -> InboundBatch:
        """Parse a direct batch object or an API Gateway proxy event."""

        if not isinstance(event, Mapping):
            raise IngressError("event must be a mapping")

        payload = event
        if "body" in event:
            body = event["body"]
            if isinstance(body, str):
                try:
                    if event.get("isBase64Encoded") is True:
                        body = base64.b64decode(body, validate=True).decode("utf-8")
                    payload = json.loads(body)
                except (binascii.Error, UnicodeDecodeError) as exc:
                    raise IngressError(
                        f"API Gateway body is invalid base64: {exc}"
                    ) from exc
                except json.JSONDecodeError as exc:
                    raise IngressError(f"body is not valid JSON: {exc.msg}") from exc
            elif isinstance(body, Mapping):
                payload = body
            else:
                raise IngressError("API Gateway body must be JSON")

        if not isinstance(payload, Mapping):
            raise IngressError("batch payload must be a mapping")

        return self._parse_payload(payload)

    def _parse_payload(self, payload: Mapping[str, Any]) -> InboundBatch:
        batchsize = payload.get("batchsize")
        concurrency = payload.get("concurrency")
        size = payload.get("size")
        content_type = payload.get("file-type")
        data = payload.get("data")
        encoded = payload.get("isBase64Encoded")

        if type(batchsize) is not int or batchsize <= 0:
            raise IngressError("batchsize must be a positive integer")
        if type(concurrency) is not int or concurrency <= 0:
            raise IngressError("concurrency must be a positive integer")
        if type(size) is not int or size <= 0:
            raise IngressError("size must be a positive integer")
        if not isinstance(content_type, str) or not content_type.strip():
            raise IngressError("file-type must be a non-empty string")
        if not isinstance(data, list) or not all(isinstance(item, str) for item in data):
            raise IngressError("data must be a list of encoded strings")
        if size != len(data):
            raise IngressError("size must equal the number of data items")
        if encoded is not True:
            raise IngressError("isBase64Encoded must be true")
        if size > batchsize * concurrency:
            raise IngressError("size exceeds batchsize * concurrency")

        batch_id = self._id_factory()
        request_ids = payload.get("request_ids")
        if request_ids is None:
            request_ids = [self._id_factory() for _ in range(size)]
        if (
            not isinstance(request_ids, list)
            or len(request_ids) != size
            or not all(isinstance(item, str) and item for item in request_ids)
        ):
            raise IngressError("request_ids must contain one non-empty ID per item")

        arrival_offsets = self._arrival_offsets(payload, size=size)
        received_at_ms = self._clock.now_ms()
        requests: list[Request] = []
        for request_id, encoded_payload, offset_ms in zip(
            request_ids,
            data,
            arrival_offsets,
            strict=True,
        ):
            try:
                decoded = base64.b64decode(encoded_payload, validate=True)
                request_received_at_ms = received_at_ms + offset_ms
                if request_received_at_ms < 0:
                    raise IngressError("request arrival timestamp cannot be negative")
                requests.append(
                    Request(
                        request_id=request_id,
                        payload=decoded,
                        content_type=content_type,
                        received_at_ms=request_received_at_ms,
                    )
                )
            except (binascii.Error, ValueError, ContractError) as exc:
                raise IngressError(f"invalid request payload: {exc}") from exc

        try:
            return InboundBatch(
                batch_id=batch_id,
                batchsize=batchsize,
                concurrency=concurrency,
                requests=tuple(requests),
                received_at_ms=received_at_ms,
            )
        except ContractError as exc:
            raise IngressError(str(exc)) from exc

    def _arrival_offsets(
        self,
        payload: Mapping[str, Any],
        *,
        size: int,
    ) -> tuple[float, ...]:
        """Return ordered per-request arrival offsets from the batch receipt."""

        raw_offsets = payload.get("request_arrival_offsets_ms")
        if raw_offsets is None:
            if self._require_request_arrivals and size > 1:
                raise IngressError(
                    "request_arrival_offsets_ms is required for multi-request batches"
                )
            return (0.0,) * size
        if not isinstance(raw_offsets, list) or len(raw_offsets) != size:
            raise IngressError(
                "request_arrival_offsets_ms must contain one offset per request"
            )

        offsets: list[float] = []
        for value in raw_offsets:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(float(value))
                or value > 0
            ):
                raise IngressError(
                    "request arrival offsets must be finite non-positive numbers"
                )
            offsets.append(float(value))
        if any(later < earlier for earlier, later in zip(offsets, offsets[1:])):
            raise IngressError("request arrival offsets must be non-decreasing")
        return tuple(offsets)
