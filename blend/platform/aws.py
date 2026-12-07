"""AWS Lambda platform adapter with injectable clients."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..contracts import Batch, BatchResult, RouteRevision, ServingConfig
from ..errors import BlendError
from ..serving.wire import decode_batch_result, encode_batch


class PlatformError(BlendError):
    """The platform rejected a deployment or invocation."""


class PlatformReadinessError(PlatformError):
    """A provisioned function did not become ready before its deadline."""


@dataclass(frozen=True, slots=True)
class AWSPlatformConfig:
    function_prefix: str
    code_s3_bucket: str
    code_s3_key: str
    role_arn: str
    handler: str
    runtime: str = "python3.11"
    lambda_timeout_s: int = 300
    region: str | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "function_prefix",
            "code_s3_bucket",
            "code_s3_key",
            "role_arn",
            "handler",
            "runtime",
        ):
            if not getattr(self, field_name):
                raise ValueError(f"{field_name} must be non-empty")
        if self.lambda_timeout_s <= 0:
            raise ValueError("lambda_timeout_s must be positive")


def _default_lambda_client(region: str | None) -> Any:
    try:
        import boto3
    except ImportError as exc:
        raise PlatformError(
            "boto3 is not installed; install requirements.txt"
        ) from exc
    return boto3.client("lambda", region_name=region)


class AWSPlatformAdapter:
    def __init__(
        self,
        *,
        config: AWSPlatformConfig,
        lambda_client: Any | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._config = config
        self._lambda = lambda_client or _default_lambda_client(config.region)
        self._clock = clock
        self._sleep = sleep

    def provision(self, config: ServingConfig) -> RouteRevision:
        function_name = (
            f"{self._config.function_prefix}-{config.revision}-"
            f"{uuid.uuid4().hex[:8]}"
        )
        try:
            self._lambda.create_function(
                FunctionName=function_name,
                Runtime=self._config.runtime,
                Role=self._config.role_arn,
                Handler=self._config.handler,
                Code={
                    "S3Bucket": self._config.code_s3_bucket,
                    "S3Key": self._config.code_s3_key,
                },
                MemorySize=config.memory_mb,
                Timeout=self._config.lambda_timeout_s,
            )
        except Exception as exc:
            raise PlatformError(f"failed to provision function: {exc}") from exc
        return RouteRevision(
            route_id=function_name,
            config=config,
            updated_at_ms=self._clock() * 1000,
        )

    def wait_until_ready(self, route: RouteRevision, timeout_s: float) -> bool:
        deadline = self._clock() + timeout_s
        while True:
            try:
                response = self._lambda.get_function_configuration(
                    FunctionName=route.route_id
                )
            except Exception as exc:
                raise PlatformError(
                    f"failed to read function readiness: {exc}"
                ) from exc
            state = response.get("State", "Active")
            update_status = response.get("LastUpdateStatus", "Successful")
            if state == "Active" and update_status in {None, "Successful"}:
                return True
            if self._clock() >= deadline:
                return False
            self._sleep(min(1.0, max(0.0, deadline - self._clock())))

    def warm(self, route: RouteRevision, request_count: int) -> None:
        if type(request_count) is not int or request_count <= 0:
            raise ValueError("request_count must be a positive integer")
        payload = json.dumps(
            {
                "warmup": True,
                "revision": route.config.revision,
                "batchsize": route.config.batchsize,
                "concurrency": route.config.concurrency,
                "request_count": request_count,
            }
        ).encode("utf-8")
        for _ in range(request_count):
            try:
                self._lambda.invoke(
                    FunctionName=route.route_id,
                    InvocationType="RequestResponse",
                    Payload=payload,
                )
            except Exception as exc:
                raise PlatformError(f"failed to warm function: {exc}") from exc

    def probe(self, route: RouteRevision, config: ServingConfig) -> float:
        payload = json.dumps(
            {
                "latency_probe": True,
                "revision": config.revision,
                "batchsize": config.batchsize,
                "concurrency": config.concurrency,
                "memory_mb": config.memory_mb,
                "size": config.batchsize * config.concurrency,
            }
        ).encode("utf-8")
        started = self._clock()
        try:
            self._lambda.invoke(
                FunctionName=route.route_id,
                InvocationType="RequestResponse",
                Payload=payload,
            )
        except Exception as exc:
            raise PlatformError(f"latency probe failed: {exc}") from exc
        return max(0.0, (self._clock() - started) * 1000)

    def invoke(self, route: RouteRevision, batch: Batch) -> BatchResult:
        payload = json.dumps(encode_batch(batch)).encode("utf-8")
        try:
            response = self._lambda.invoke(
                FunctionName=route.route_id,
                InvocationType="RequestResponse",
                Payload=payload,
            )
        except Exception as exc:
            raise PlatformError(f"failed to invoke function: {exc}") from exc
        if response.get("FunctionError"):
            raise PlatformError(
                f"function returned {response['FunctionError']}"
            )
        raw_payload = response.get("Payload")
        if hasattr(raw_payload, "read"):
            raw_payload = raw_payload.read()
        if isinstance(raw_payload, bytes):
            raw_payload = raw_payload.decode("utf-8")
        if not isinstance(raw_payload, str):
            raise PlatformError("function returned an invalid payload")
        try:
            decoded = json.loads(raw_payload)
            if (
                isinstance(decoded, dict)
                and "statusCode" in decoded
                and "body" in decoded
            ):
                body = decoded["body"]
                decoded = json.loads(body) if isinstance(body, str) else body
            if not isinstance(decoded, dict):
                raise ValueError("response must be an object")
            return decode_batch_result(decoded)
        except Exception as exc:
            raise PlatformError(f"failed to decode function response: {exc}") from exc

    def retire(self, route: RouteRevision) -> None:
        try:
            self._lambda.delete_function(FunctionName=route.route_id)
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code")
            if code != "ResourceNotFoundException":
                raise PlatformError(f"failed to retire function: {exc}") from exc
