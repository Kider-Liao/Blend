"""Standalone local Blend process."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from io import BytesIO, TextIOBase
from pathlib import Path
from threading import Thread
from typing import Any

from PIL import Image

from .clock import SystemClock
from .config_manager import (
    AsyncConfigurationManager,
    ConfigurationObjective,
    ConfigurationTuner,
    LatencyGPModel,
    Pricing,
    ProviderPolicy,
    SearchSpace,
    ServingCandidate,
)
from .config_manager.store import JsonConfigStore
from .config_manager import TuningConfig
from .contracts import ServingConfig
from .control_plane import ControlPlaneService, ControlPlaneSettings
from .edge import RequestPipeline
from .ingress import IngressParser
from .limits import MAX_WORKER_PROCESSES
from .load_detector import (
    TuningSignalQueue,
    WorkloadDetector,
    WorkloadDetectorConfig,
    WorkloadMonitor,
)
from .platform import LocalPlatformAdapter
from .profiling import GetLatencyFunction, TwoSampleProfiler
from .request_handler import BatchingQueue, Dispatcher, RequestHandler, TimeoutPolicy
from .routing import AtomicRouter
from .serving import ResNet50Adapter
from .serving.models import load_class_labels
from .switching import LiveSwitchManager, SwitchStateMachine
from .telemetry import JsonLineTelemetry, new_run_context

log = logging.getLogger(__name__)


class GPModelPredictor:
    def __init__(self, model: LatencyGPModel) -> None:
        self._model = model

    def predict(
        self,
        *,
        batchsize: int,
        concurrency: int,
        memory_mb: int,
    ) -> float:
        return self._model.predict(
            ServingCandidate(
                batchsize=batchsize,
                concurrency=concurrency,
                memory_mb=memory_mb,
            )
        ).mean_ms


@dataclass(slots=True)
class BlendRuntime:
    pipeline: RequestPipeline
    control_plane: ControlPlaneService
    config_manager: AsyncConfigurationManager
    serving_platform: LocalPlatformAdapter
    profiling_platform: LocalPlatformAdapter


def _blank_png() -> bytes:
    output = BytesIO()
    Image.new("RGB", (224, 224), color=(0, 0, 0)).save(output, format="PNG")
    return output.getvalue()


def _provider_policy(args: argparse.Namespace) -> ProviderPolicy:
    return ProviderPolicy(
        memory_min_mb=args.memory_min_mb,
        memory_max_mb=args.memory_max_mb,
        memory_quantum_mb=64,
        memory_per_vcpu_mb=args.memory_per_vcpu_mb,
        max_vcpus=args.max_vcpus,
        model_memory_mb=args.model_memory_mb,
        request_memory_mb=args.request_memory_mb,
        max_batchsize_per_chunk=args.max_batchsize,
        max_total_batch=args.max_total_batch,
    )


def build_runtime(args: argparse.Namespace) -> BlendRuntime:
    clock = SystemClock()
    run_context = new_run_context(clock)
    telemetry = JsonLineTelemetry(sys.stderr)
    initial_config = ServingConfig(
        revision=1,
        batchsize=args.batchsize,
        concurrency=args.concurrency,
        memory_mb=args.memory_mb,
        slo_ms=args.slo_ms,
    )
    labels = load_class_labels(args.labels_path)

    serving_platform = LocalPlatformAdapter(
        adapter=ResNet50Adapter(
            model_path=args.model_path,
            labels=labels,
        ),
        workers=MAX_WORKER_PROCESSES,
        warmup_payload=_blank_png(),
        warmup_content_type="image",
        clock=clock,
    )
    profiling_platform = LocalPlatformAdapter(
        adapter=ResNet50Adapter(
            model_path=args.model_path,
            labels=labels,
        ),
        workers=MAX_WORKER_PROCESSES,
        warmup_payload=_blank_png(),
        warmup_content_type="image",
        clock=clock,
    )
    initial_route = serving_platform.provision(initial_config)
    router = AtomicRouter(initial_route)

    model_checkpoint = Path(args.model_checkpoint)
    model = (
        LatencyGPModel.load(model_checkpoint)
        if model_checkpoint.is_file()
        else LatencyGPModel(random_state=args.random_seed)
    )
    profiler = TwoSampleProfiler(
        probe=GetLatencyFunction(
            platform=profiling_platform,
            readiness_timeout_s=args.readiness_timeout_s,
        ),
        clock=clock,
    )
    policy = _provider_policy(args)
    tuner = ConfigurationTuner(
        search_space=SearchSpace(policy),
        objective=ConfigurationObjective(
            pricing=Pricing(include_request_charge=args.include_p2),
            policy=policy,
        ),
        model=model,
        profiler=profiler,
        config=TuningConfig(
            initial_points=args.initial_points,
            max_iterations=args.max_tuning_iterations,
            convergence_patience=args.convergence_patience,
        ),
        clock=clock,
    )
    config_manager = AsyncConfigurationManager(
        tuner=tuner,
        store=JsonConfigStore(Path(args.config_store)),
        model=model,
        fallback=initial_config,
        model_path=model_checkpoint,
    )

    dispatcher = Dispatcher(
        router=router,
        invoker=serving_platform,
        clock=clock,
    )
    handler = RequestHandler(
        queue=BatchingQueue(capacity=args.queue_capacity),
        dispatcher=dispatcher,
        router=router,
        clock=clock,
        timeout_policy=TimeoutPolicy(GPModelPredictor(model)),
    )
    switch_manager = LiveSwitchManager(
        platform=serving_platform,
        router=router,
        state_machine=SwitchStateMachine(),
        drainable=handler,
        readiness_timeout_s=args.readiness_timeout_s,
        drain_timeout_s=args.drain_timeout_s,
        telemetry=telemetry,
        clock=clock,
        run_context=run_context,
    )
    workload_detector = WorkloadDetector(
        config=WorkloadDetectorConfig(
            initial_slot_s=args.initial_slot_s,
            change_point_history_s=args.slot_history_s,
            arrival_history_s=args.slot_history_s,
        )
    )
    workload_monitor = WorkloadMonitor(
        detector=workload_detector,
        signals=TuningSignalQueue(capacity=1),
    )
    control_plane = ControlPlaneService(
        workload_monitor=workload_monitor,
        config_manager=config_manager,
        switch_manager=switch_manager,
        router=router,
        settings=ControlPlaneSettings(
            tuning_timeout_s=args.tuning_timeout_s,
            idle_slot_s=args.idle_slot_s,
        ),
        telemetry=telemetry,
        clock=clock,
        run_context=run_context,
    )
    pipeline = RequestPipeline(
        ingress=IngressParser(clock, require_request_arrivals=True),
        router=router,
        handler=handler,
        telemetry=telemetry,
        run_context=run_context,
        request_observer=control_plane,
        enqueue_timeout_ms=0,
    )
    return BlendRuntime(
        pipeline=pipeline,
        control_plane=control_plane,
        config_manager=config_manager,
        serving_platform=serving_platform,
        profiling_platform=profiling_platform,
    )


def _dispatch_loop(
    runtime: BlendRuntime,
    failures: list[BaseException],
) -> None:
    try:
        while True:
            outcome = runtime.pipeline.handler.dispatch_next(wait=True)
            if outcome is None:
                return
            print(json.dumps(_encode_outcome(outcome.result)), flush=True)
    except BaseException as exc:
        failures.append(exc)


def _encode_outcome(result) -> dict[str, Any]:
    from .serving.wire import encode_batch_result

    return encode_batch_result(result)


def _input_stream(path: str) -> TextIOBase:
    return sys.stdin if path == "-" else open(path, "r", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Blend locally without AWS")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--labels-path", required=True)
    parser.add_argument("--input", default="-")
    parser.add_argument("--batchsize", type=int, default=4)
    parser.add_argument(
        "--concurrency",
        type=int,
        choices=range(1, MAX_WORKER_PROCESSES + 1),
        default=2,
    )
    parser.add_argument("--memory-mb", type=int, default=1024)
    parser.add_argument("--slo-ms", type=float, default=2000)
    parser.add_argument("--queue-capacity", type=int, default=1024)
    parser.add_argument("--initial-slot-s", type=float, default=300)
    parser.add_argument("--slot-history-s", type=float, default=300)
    parser.add_argument("--idle-slot-s", type=float, default=300)
    parser.add_argument("--tuning-timeout-s", type=float, default=600)
    parser.add_argument("--readiness-timeout-s", type=float, default=30)
    parser.add_argument("--drain-timeout-s", type=float, default=30)
    parser.add_argument("--memory-min-mb", type=int, default=128)
    parser.add_argument("--memory-max-mb", type=int, default=10240)
    parser.add_argument("--memory-per-vcpu-mb", type=int, default=1769)
    parser.add_argument(
        "--max-vcpus",
        type=int,
        choices=range(1, MAX_WORKER_PROCESSES + 1),
        default=MAX_WORKER_PROCESSES,
    )
    parser.add_argument("--model-memory-mb", type=int, default=256)
    parser.add_argument("--request-memory-mb", type=int, default=1)
    parser.add_argument("--max-batchsize", type=int, default=16)
    parser.add_argument("--max-total-batch", type=int, default=128)
    parser.add_argument("--initial-points", type=int, default=6)
    parser.add_argument("--max-tuning-iterations", type=int, default=8)
    parser.add_argument("--convergence-patience", type=int, default=2)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--include-p2", action="store_true")
    parser.add_argument("--config-store", default=".blend_state/config.json")
    parser.add_argument(
        "--model-checkpoint",
        default=".blend_state/latency-model.json",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    runtime = build_runtime(args)
    runtime.control_plane.start()
    dispatch_failures: list[BaseException] = []
    dispatcher_thread = Thread(
        target=_dispatch_loop,
        args=(runtime, dispatch_failures),
        name="blend-dispatch",
    )
    dispatcher_thread.start()
    stream = _input_stream(args.input)
    try:
        for line in stream:
            if not line.strip():
                continue
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError("each input line must contain a JSON object")
            runtime.pipeline.accept(event)
    except KeyboardInterrupt:
        log.info("stopping on keyboard interrupt")
    finally:
        runtime.pipeline.handler.close()
        dispatcher_thread.join(timeout=args.drain_timeout_s)
        runtime.control_plane.stop()
        runtime.config_manager.shutdown()
        runtime.serving_platform.close()
        runtime.profiling_platform.close()
        if stream is not sys.stdin:
            stream.close()
    if dispatcher_thread.is_alive():
        raise RuntimeError("request dispatcher did not drain in time")
    if dispatch_failures:
        raise RuntimeError("request dispatcher failed") from dispatch_failures[0]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
