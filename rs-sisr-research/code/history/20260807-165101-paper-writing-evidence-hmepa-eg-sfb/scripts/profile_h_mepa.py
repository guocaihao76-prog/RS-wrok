#!/usr/bin/env python3
"""Reproducible structural-cost profiler for formal MG-SFB and H-MEPA.

The script never runs a long profile implicitly. A mode, SMM extension directory,
and JSON output path are required. Exact whole-model MAC/FLOP is deliberately
reported as unavailable when THOP or torch.profiler omits SMM/FFT work.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import importlib
import importlib.util
import io
import json
import math
import multiprocessing
import os
import queue as queue_module
import re
import statistics
import subprocess
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
import yaml


PROJECT_ROOT = Path(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
DEFAULT_BASELINE_CONFIG = "options/train/train_EFMSRv2_MGSFB_AID_x4.yml"
DEFAULT_CANDIDATE_CONFIG = "options/train/train_HMEPAEGSFBSR_AID_x4.yml"
MODEL_LABELS = ("MG-SFB", "H-MEPA-EG-SFB")
MODEL_SOURCE_PATHS = (
    "basicsr/archs/h_mepa.py",
    "basicsr/archs/efmsr_arch.py",
    "basicsr/archs/sfb.py",
    "options/train/train_EFMSRv2_MGSFB_AID_x4.yml",
    "options/train/train_HMEPAEGSFBSR_AID_x4.yml",
)
PROFILER_SOURCE_PATH = "scripts/profile_h_mepa.py"
_DLL_HANDLES: List[Any] = []


class SourceMismatchError(RuntimeError):
    """Raised when declared model or profiler provenance is not reproducible."""


def _absolute_path(path: str, relative_to_project: bool = False) -> Path:
    value = Path(path)
    if not value.is_absolute() and relative_to_project:
        value = PROJECT_ROOT / value
    return Path(os.path.abspath(str(value)))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def _git_head() -> str:
    completed = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _git_output(arguments: Sequence[str]) -> str:
    completed = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _dirty_paths(paths: Sequence[str]) -> List[str]:
    dirty = set()
    for arguments in (
        ["diff", "--name-only", "--", *paths],
        ["diff", "--cached", "--name-only", "--", *paths],
        ["ls-files", "--others", "--exclude-standard", "--", *paths],
    ):
        dirty.update(filter(None, _git_output(arguments).splitlines()))
    return sorted(dirty)


def validate_source_provenance(measurement_source_commit: str) -> Mapping[str, Any]:
    try:
        _git_output(["cat-file", "-e", f"{measurement_source_commit}^{{commit}}"])
    except subprocess.CalledProcessError as exception:
        raise SourceMismatchError(
            f"Declared measurement commit does not exist: {measurement_source_commit}"
        ) from exception

    actual_head = _git_head()
    model_diff_to_head = list(
        filter(
            None,
            _git_output(
                [
                    "diff",
                    "--name-only",
                    f"{measurement_source_commit}..{actual_head}",
                    "--",
                    *MODEL_SOURCE_PATHS,
                ]
            ).splitlines(),
        )
    )
    model_dirty_paths = _dirty_paths(MODEL_SOURCE_PATHS)
    profiler_dirty_paths = _dirty_paths((PROFILER_SOURCE_PATH,))
    if model_diff_to_head or model_dirty_paths or profiler_dirty_paths:
        raise SourceMismatchError(
            "SOURCE_MISMATCH: "
            f"model_diff_to_head={model_diff_to_head}, "
            f"model_dirty_paths={model_dirty_paths}, "
            f"profiler_dirty_paths={profiler_dirty_paths}"
        )
    return {
        "measurement_source_commit": measurement_source_commit,
        "measurement_commit_exists": True,
        "actual_head": actual_head,
        "profiler_source_commit": actual_head,
        "profiler_source_path": PROFILER_SOURCE_PATH,
        "checked_model_paths": list(MODEL_SOURCE_PATHS),
        "model_diff_to_head": model_diff_to_head,
        "model_dirty_paths": model_dirty_paths,
        "profiler_dirty_paths": profiler_dirty_paths,
        "status": "MATCH",
    }


def measurement_health_failures(measurement: Mapping[str, Any]) -> List[str]:
    """Return formal health failures that must make the profiler exit nonzero."""
    failures = []
    for result in measurement.get("results", []):
        label = str(result.get("label", "unknown"))
        failed_checks = []
        for key in (
            "finite_output",
            "finite_loss",
            "finite_gradients",
            "all_required_gradients_present",
        ):
            if result.get(key) is False:
                failed_checks.append(key)
        if result.get("missing_gradient_names"):
            failed_checks.append("missing_gradient_names")
        if result.get("nonfinite_gradient_names"):
            failed_checks.append("nonfinite_gradient_names")
        if failed_checks:
            failures.append(f"{label}: {', '.join(failed_checks)}")
    return failures


def _nvidia_smi() -> Mapping[str, Optional[str]]:
    command = [
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
        name, driver, memory_mib = [
            field.strip() for field in completed.stdout.splitlines()[0].split(",")
        ]
        return {
            "gpu_name": name,
            "driver_version": driver,
            "dedicated_memory_mib": memory_mib,
        }
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return {
            "gpu_name": None,
            "driver_version": None,
            "dedicated_memory_mib": None,
        }


def _install_optional_import_stubs() -> Mapping[str, bool]:
    fvcore_available = importlib.util.find_spec("fvcore") is not None
    thop_available = importlib.util.find_spec("thop") is not None
    if not fvcore_available:
        fvcore = types.ModuleType("fvcore")
        fvcore_nn = types.ModuleType("fvcore.nn")
        fvcore_nn.parameter_count_table = lambda *args, **kwargs: ""
        fvcore.nn = fvcore_nn
        sys.modules.setdefault("fvcore", fvcore)
        sys.modules.setdefault("fvcore.nn", fvcore_nn)
    if not thop_available:
        thop = types.ModuleType("thop")

        def unavailable_profile(*args, **kwargs):
            raise RuntimeError("THOP is not installed in this environment.")

        thop.profile = unavailable_profile
        thop.clever_format = lambda values, *args, **kwargs: values
        sys.modules.setdefault("thop", thop)
    return {
        "fvcore_available": fvcore_available,
        "thop_available": thop_available,
    }


def configure_runtime(smm_extension_dir: str) -> Mapping[str, Any]:
    extension_dir = _absolute_path(smm_extension_dir)
    if not extension_dir.is_dir():
        raise FileNotFoundError(
            f"SMM extension directory does not exist: {extension_dir}"
        )
    torch_lib = Path(torch.__file__).parent / "lib"
    os.environ["PATH"] = os.pathsep.join(
        (str(torch_lib), str(extension_dir), os.environ.get("PATH", ""))
    )
    if hasattr(os, "add_dll_directory"):
        _DLL_HANDLES.append(os.add_dll_directory(str(torch_lib)))
        _DLL_HANDLES.append(os.add_dll_directory(str(extension_dir)))
    if str(extension_dir) not in sys.path:
        sys.path.insert(0, str(extension_dir))
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    optional = _install_optional_import_stubs()
    smm_cuda = importlib.import_module("smm_cuda")
    artifact = _absolute_path(str(smm_cuda.__file__))
    expected_parent = os.path.normcase(os.path.abspath(str(extension_dir)))
    actual_parent = os.path.normcase(os.path.abspath(str(artifact.parent)))
    if actual_parent != expected_parent:
        raise RuntimeError(
            "Imported smm_cuda from an unexpected directory: "
            f"expected={extension_dir}, actual={artifact}"
        )
    return {
        **optional,
        "smm_extension_dir": str(extension_dir),
        "smm_artifact": {
            "path": str(artifact),
            "filename": artifact.name,
            "size_bytes": artifact.stat().st_size,
            "sha256": _sha256(artifact),
            "python_abi": sys.implementation.cache_tag,
        },
        "torch_lib_path": str(torch_lib),
    }


def _registry():
    import basicsr.archs  # noqa: F401
    from basicsr.utils.registry import ARCH_REGISTRY

    return ARCH_REGISTRY


def load_network(config_path: str) -> Tuple[Mapping[str, Any], Mapping[str, Any]]:
    path = _absolute_path(config_path, relative_to_project=True)
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    network = copy.deepcopy(config["network_g"])
    architecture_type = network.pop("type")
    model = _registry().get(architecture_type)(**network)
    return model, config


def _parameter_count(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def nearest_rank(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ValueError("nearest_rank requires at least one measurement.")
    if not 0.0 < probability <= 1.0:
        raise ValueError("probability must be in (0, 1].")
    ordered = sorted(values)
    return ordered[math.ceil(probability * len(ordered)) - 1]


def _metrics(intervals_ms: Sequence[float], batch_size: int) -> Mapping[str, float]:
    return {
        "median_ms": statistics.median(intervals_ms),
        "p95_nearest_rank_ms": nearest_rank(intervals_ms, 0.95),
        "throughput_images_s": batch_size * len(intervals_ms)
        / (sum(intervals_ms) / 1000.0),
    }


def evaluate_inference_health(output: torch.Tensor) -> Mapping[str, Any]:
    finite_output = bool(torch.isfinite(output).all().item())
    return {
        "status": "PASS" if finite_output else "FAIL",
        "finite_output": finite_output,
    }


def evaluate_training_health(
    model: torch.nn.Module,
    output: torch.Tensor,
    loss: torch.Tensor,
) -> Mapping[str, Any]:
    finite_output = bool(torch.isfinite(output).all().item())
    finite_loss = bool(torch.isfinite(loss).item())
    missing_gradient_names = []
    nonfinite_gradient_names = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            missing_gradient_names.append(name)
        elif not bool(torch.isfinite(parameter.grad).all().item()):
            nonfinite_gradient_names.append(name)
    passed = (
        finite_output
        and finite_loss
        and not missing_gradient_names
        and not nonfinite_gradient_names
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "finite_output": finite_output,
        "finite_loss": finite_loss,
        "finite_gradients": not nonfinite_gradient_names,
        "all_required_gradients_present": not missing_gradient_names,
        "missing_gradient_names": missing_gradient_names,
        "nonfinite_gradient_names": nonfinite_gradient_names,
    }


def _comparison(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    metric_names: Iterable[str],
) -> Optional[Mapping[str, Mapping[str, float]]]:
    if baseline.get("status") != "PASS" or candidate.get("status") != "PASS":
        return None
    output: Dict[str, Mapping[str, float]] = {}
    for metric in metric_names:
        baseline_value = float(baseline[metric])
        candidate_value = float(candidate[metric])
        output[metric] = {
            "baseline": baseline_value,
            "candidate": candidate_value,
            "absolute_delta": candidate_value - baseline_value,
            "percent_delta": (candidate_value / baseline_value - 1.0) * 100.0,
        }
    return output


def _model_specs(args: argparse.Namespace) -> Sequence[Tuple[str, str]]:
    return (
        (MODEL_LABELS[0], args.baseline_config),
        (MODEL_LABELS[1], args.candidate_config),
    )


def _shared_input(seed: int, batch_size: int, size: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.randn(batch_size, 3, size, size, generator=generator)


def _cleanup_cuda(*objects: Any) -> None:
    del objects
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _inference_case(
    label: str,
    config_path: str,
    args: argparse.Namespace,
    use_amp: bool,
) -> Mapping[str, Any]:
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model, _ = load_network(config_path)
    parameters = _parameter_count(model)
    model = model.eval().cuda()
    input_tensor = _shared_input(
        args.seed, args.batch_size, args.input_size
    ).cuda()
    output = None
    intervals_ms: List[float] = []
    completed_warmups = 0
    completed_measurements = 0
    try:
        amp_context = (
            torch.autocast("cuda", dtype=torch.float16)
            if use_amp
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), amp_context:
            for _ in range(args.warmup):
                output = model(input_tensor)
                completed_warmups += 1
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            for _ in range(args.measured):
                torch.cuda.synchronize()
                start = time.perf_counter()
                output = model(input_tensor)
                torch.cuda.synchronize()
                intervals_ms.append((time.perf_counter() - start) * 1000.0)
                completed_measurements += 1
        values = _metrics(intervals_ms, args.batch_size)
        health = evaluate_inference_health(output)
        return {
            "label": label,
            "config": config_path,
            "status": health["status"],
            "parameters": parameters,
            "batch_size": args.batch_size,
            "input_shape": list(input_tensor.shape),
            "completed_warmups": completed_warmups,
            "completed_measurements": completed_measurements,
            "intervals_ms": intervals_ms,
            **values,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "finite_output": health["finite_output"],
            "oom": False,
        }
    except torch.cuda.OutOfMemoryError as exception:
        return {
            "label": label,
            "config": config_path,
            "status": "OOM",
            "parameters": parameters,
            "completed_warmups": completed_warmups,
            "completed_measurements": completed_measurements,
            "intervals_ms": intervals_ms,
            "exception_type": type(exception).__name__,
            "exception": str(exception),
            "oom": True,
        }
    except Exception as exception:
        return {
            "label": label,
            "config": config_path,
            "status": "FAIL",
            "parameters": parameters,
            "completed_warmups": completed_warmups,
            "completed_measurements": completed_measurements,
            "intervals_ms": intervals_ms,
            "exception_type": type(exception).__name__,
            "exception": str(exception),
            "oom": False,
        }
    finally:
        _cleanup_cuda(model, input_tensor, output)


def run_inference(args: argparse.Namespace, use_amp: bool) -> Mapping[str, Any]:
    results = [
        _inference_case(label, config, args, use_amp)
        for label, config in _model_specs(args)
    ]
    comparison = _comparison(
        results[0],
        results[1],
        (
            "parameters",
            "median_ms",
            "p95_nearest_rank_ms",
            "throughput_images_s",
            "peak_allocated_bytes",
        ),
    )
    if comparison is not None:
        gate = "PASS"
    elif all(result.get("status") == "FAIL" for result in results) and use_amp:
        gate = "SHARED_FAILURE"
    else:
        gate = "FAIL"
    return {
        "gate": gate,
        "protocol": {
            "dtype": "amp-float16" if use_amp else "float32",
            "mode": "eval/inference_mode",
            "seed": args.seed,
            "batch_size": args.batch_size,
            "input_size": args.input_size,
            "warmups": args.warmup,
            "measurements": args.measured,
            "cuda_sync": "after warmup and before/after every measured forward",
            "p95": "nearest-rank",
        },
        "results": results,
        "comparison": comparison,
    }


def _training_worker(payload: Mapping[str, Any], output_queue: Any) -> None:
    completed_warmups = 0
    completed_measurements = 0
    model = None
    optimizer = None
    lr = None
    gt = None
    output = None
    loss = None
    intervals_ms: List[float] = []
    try:
        configure_runtime(payload["smm_extension_dir"])
        torch.manual_seed(payload["seed"])
        torch.cuda.manual_seed_all(payload["seed"])
        model, config = load_network(payload["config"])
        scale = int(config["scale"])
        if payload["gt_size"] % scale != 0:
            raise ValueError("gt_size must be divisible by the configured scale.")
        lr_size = payload["gt_size"] // scale
        generator = torch.Generator(device="cpu")
        generator.manual_seed(payload["seed"])
        lr = torch.randn(
            payload["batch_size"], 3, lr_size, lr_size, generator=generator
        ).cuda()
        gt = torch.randn(
            payload["batch_size"],
            3,
            payload["gt_size"],
            payload["gt_size"],
            generator=generator,
        ).cuda()
        model = model.train().cuda()

        optimizer_config = copy.deepcopy(config["train"]["optim_g"])
        optimizer_type = optimizer_config.pop("type")
        if optimizer_type != "Adam":
            raise ValueError(f"Expected Adam, received {optimizer_type!r}.")
        pixel_config = config["train"]["pixel_opt"]
        if pixel_config != {
            "type": "L1Loss",
            "loss_weight": 1.0,
            "reduction": "mean",
        }:
            raise ValueError(f"Unexpected pixel loss: {pixel_config!r}")
        optimizer_config["betas"] = tuple(optimizer_config["betas"])
        optimizer = torch.optim.Adam(model.parameters(), **optimizer_config)

        for _ in range(payload["warmup"]):
            optimizer.zero_grad(set_to_none=True)
            output = model(lr)
            loss = F.l1_loss(output, gt, reduction="mean")
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize()
            completed_warmups += 1
            output_queue.put(
                {
                    "kind": "progress",
                    "phase": "warmup",
                    "completed_warmups": completed_warmups,
                    "completed_measurements": completed_measurements,
                }
            )

        torch.cuda.reset_peak_memory_stats()
        for _ in range(payload["measured"]):
            torch.cuda.synchronize()
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            output = model(lr)
            loss = F.l1_loss(output, gt, reduction="mean")
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize()
            intervals_ms.append((time.perf_counter() - start) * 1000.0)
            completed_measurements += 1
            output_queue.put(
                {
                    "kind": "progress",
                    "phase": "measurement",
                    "completed_warmups": completed_warmups,
                    "completed_measurements": completed_measurements,
                    "interval_ms": intervals_ms[-1],
                }
            )

        health = evaluate_training_health(model, output, loss)
        values = _metrics(intervals_ms, payload["batch_size"])
        result = {
            "kind": "result",
            "label": payload["label"],
            "config": payload["config"],
            "status": health["status"],
            "batch_size": payload["batch_size"],
            "lr_shape": list(lr.shape),
            "gt_shape": list(gt.shape),
            "completed_warmups": completed_warmups,
            "completed_measurements": completed_measurements,
            "intervals_ms": intervals_ms,
            **values,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "final_loss": float(loss.item()),
            **{key: value for key, value in health.items() if key != "status"},
            "oom": False,
            "optimizer": {
                "type": "Adam",
                "lr": optimizer_config["lr"],
                "betas": list(optimizer_config["betas"]),
                "weight_decay": optimizer_config["weight_decay"],
            },
            "loss": pixel_config,
        }
    except torch.cuda.OutOfMemoryError as exception:
        result = {
            "kind": "result",
            "label": payload["label"],
            "config": payload["config"],
            "status": "OOM",
            "completed_warmups": completed_warmups,
            "completed_measurements": completed_measurements,
            "intervals_ms": intervals_ms,
            "exception_type": type(exception).__name__,
            "exception": str(exception),
            "oom": True,
        }
    except Exception as exception:
        result = {
            "kind": "result",
            "label": payload["label"],
            "config": payload["config"],
            "status": "FAIL",
            "completed_warmups": completed_warmups,
            "completed_measurements": completed_measurements,
            "intervals_ms": intervals_ms,
            "exception_type": type(exception).__name__,
            "exception": str(exception),
            "oom": False,
        }
    output_queue.put(result)
    del optimizer, model, lr, gt, output, loss
    torch.cuda.empty_cache()


def _drain_queue(output_queue: Any) -> List[Mapping[str, Any]]:
    messages = []
    while True:
        try:
            messages.append(output_queue.get_nowait())
        except queue_module.Empty:
            return messages


def _run_training_subprocess(
    label: str, config_path: str, args: argparse.Namespace
) -> Mapping[str, Any]:
    context = multiprocessing.get_context("spawn")
    output_queue = context.Queue()
    payload = {
        "label": label,
        "config": config_path,
        "smm_extension_dir": args.smm_extension_dir,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "gt_size": args.gt_size,
        "warmup": args.warmup,
        "measured": args.measured,
    }
    process = context.Process(target=_training_worker, args=(payload, output_queue))
    process.start()
    deadline = time.monotonic() + args.time_budget_seconds
    last_progress = {
        "completed_warmups": 0,
        "completed_measurements": 0,
    }
    confirmed_intervals_ms: List[float] = []
    result = None
    while process.is_alive() and time.monotonic() < deadline:
        process.join(timeout=min(0.5, max(0.0, deadline - time.monotonic())))
        for message in _drain_queue(output_queue):
            if message.get("kind") == "progress":
                last_progress = dict(message)
                if "interval_ms" in message:
                    confirmed_intervals_ms.append(float(message["interval_ms"]))
            elif message.get("kind") == "result":
                result = dict(message)
    if process.is_alive():
        process.terminate()
        process.join(timeout=10.0)
        return {
            "label": label,
            "config": config_path,
            "status": "TIME_BUDGET_EXCEEDED",
            "time_budget_seconds": args.time_budget_seconds,
            "completed_warmups": last_progress["completed_warmups"],
            "completed_measurements": last_progress["completed_measurements"],
            "intervals_ms": confirmed_intervals_ms,
            "oom": False,
        }
    for message in _drain_queue(output_queue):
        if message.get("kind") == "progress":
            last_progress = dict(message)
            if "interval_ms" in message:
                confirmed_intervals_ms.append(float(message["interval_ms"]))
        elif message.get("kind") == "result":
            result = dict(message)
    if result is None:
        return {
            "label": label,
            "config": config_path,
            "status": "WORKER_EXIT_WITHOUT_RESULT",
            "worker_exit_code": process.exitcode,
            "completed_warmups": last_progress["completed_warmups"],
            "completed_measurements": last_progress["completed_measurements"],
            "intervals_ms": confirmed_intervals_ms,
            "oom": False,
        }
    result.pop("kind", None)
    result["worker_exit_code"] = process.exitcode
    return result


def run_training(args: argparse.Namespace) -> Mapping[str, Any]:
    results = [
        _run_training_subprocess(label, config, args)
        for label, config in _model_specs(args)
    ]
    comparison = _comparison(
        results[0],
        results[1],
        (
            "median_ms",
            "p95_nearest_rank_ms",
            "throughput_images_s",
            "peak_allocated_bytes",
        ),
    )
    return {
        "gate": "PASS" if comparison is not None else "INCOMPLETE",
        "protocol": {
            "dtype": "float32",
            "mode": "train",
            "seed": args.seed,
            "batch_size": args.batch_size,
            "gt_size": args.gt_size,
            "lr_size": args.gt_size // 4,
            "warmups": args.warmup,
            "measurements": args.measured,
            "time_budget_seconds_per_model": args.time_budget_seconds,
            "step": "zero_grad+forward+L1+backward+Adam.step",
            "cuda_sync": "after every warmup and before/after every measured step",
            "p95": "nearest-rank",
        },
        "results": results,
        "comparison": comparison,
    }


def _strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def _mac_case(
    label: str,
    config_path: str,
    args: argparse.Namespace,
    thop_available: bool,
) -> Mapping[str, Any]:
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    input_tensor = _shared_input(
        args.seed, args.batch_size, args.input_size
    ).cuda()
    exact_parameters = None
    thop_result: Mapping[str, Any]
    if thop_available:
        import thop

        model, _ = load_network(config_path)
        exact_parameters = _parameter_count(model)
        model = model.eval().cuda()
        captured = io.StringIO()
        with torch.inference_mode(), contextlib.redirect_stdout(captured):
            partial_macs, partial_parameters = thop.profile(
                model,
                inputs=(input_tensor,),
                verbose=False,
                report_missing=True,
            )
            torch.cuda.synchronize()
        unsupported = sorted(
            {
                line.split("Cannot find rule for ", 1)[1]
                .split(". Treat it", 1)[0]
                .strip()
                for line in _strip_ansi(captured.getvalue()).splitlines()
                if "Cannot find rule for " in line
            }
        )
        thop_result = {
            "status": "REJECTED_PARTIAL",
            "partial_macs": float(partial_macs),
            "partial_parameters": float(partial_parameters),
            "exact_parameters": exact_parameters,
            "parameter_shortfall": exact_parameters - int(partial_parameters),
            "unsupported_module_types": unsupported,
            "valid_as_whole_model_macs": False,
        }
        _cleanup_cuda(model)
    else:
        thop_result = {
            "status": "UNAVAILABLE",
            "reason": "THOP is not installed.",
            "valid_as_whole_model_macs": False,
        }

    model, _ = load_network(config_path)
    if exact_parameters is None:
        exact_parameters = _parameter_count(model)
    model = model.eval().cuda()
    with torch.inference_mode(), torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        with_flops=True,
        record_shapes=True,
    ) as profiler:
        output = model(input_tensor)
        torch.cuda.synchronize()
    events = profiler.key_averages()
    tracked_keys = {
        "SMM_AmV",
        "SMM_QmK",
        "aten::fft_rfft2",
        "aten::_fft_r2c",
        "aten::fft_irfft2",
        "aten::_fft_c2r",
    }
    omitted = {
        event.key: {
            "calls": event.count,
            "reported_flops": int(event.flops or 0),
        }
        for event in events
        if event.key in tracked_keys
    }
    profiler_result = {
        "status": "REJECTED_PARTIAL",
        "recognized_flops": sum(int(event.flops or 0) for event in events),
        "zero_flop_custom_or_fft_events": omitted,
        "valid_as_whole_model_flops": False,
    }
    result = {
        "label": label,
        "config": config_path,
        "status": "UNAVAILABLE",
        "exact_parameters": exact_parameters,
        "input_shape": list(input_tensor.shape),
        "finite_output": bool(torch.isfinite(output).all().item()),
        "thop": thop_result,
        "torch_profiler": profiler_result,
        "reason": (
            "Exact whole-model MAC/FLOP is unavailable because supported-tool "
            "totals omit nonzero-cost SMM and FFT operations."
        ),
    }
    _cleanup_cuda(model, input_tensor, output, profiler)
    return result


def run_mac_diagnostics(
    args: argparse.Namespace, runtime: Mapping[str, Any]
) -> Mapping[str, Any]:
    results = [
        _mac_case(
            label,
            config,
            args,
            bool(runtime["thop_available"]),
        )
        for label, config in _model_specs(args)
    ]
    return {
        "gate": "UNAVAILABLE",
        "protocol": {
            "seed": args.seed,
            "batch_size": args.batch_size,
            "input_size": args.input_size,
            "thop_report_missing": True,
            "torch_profiler_with_flops": True,
        },
        "results": results,
        "comparison": None,
        "rule": (
            "Partial THOP/profiler totals must not be reported as "
            "whole-model MAC/FLOP."
        ),
    }


def _environment(runtime: Mapping[str, Any]) -> Mapping[str, Any]:
    thop_version = None
    if runtime["thop_available"]:
        import thop

        thop_version = getattr(thop, "__version__", None)
    return {
        "python_executable": sys.executable,
        "python_version": sys.version,
        "python_abi": sys.implementation.cache_tag,
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "cuda_device_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "thop_available": runtime["thop_available"],
        "thop_version": thop_version,
        "fvcore_available": runtime["fvcore_available"],
        "torch_lib_path": runtime["torch_lib_path"],
        "smm_artifact": runtime["smm_artifact"],
        **_nvidia_smi(),
    }


def _write_json(path: str, payload: Mapping[str, Any]) -> Path:
    output_path = _absolute_path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output_path)
    return output_path


def _write_raw_index(
    path: str,
    output_path: Path,
    payload: Mapping[str, Any],
) -> Path:
    """Index direct profiler outputs without copying or reformatting measurements."""
    index_path = _absolute_path(path)
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
    else:
        index = {
            "schema_version": 1,
            "artifact_type": "direct-profiler-output-index",
            "records": {},
        }
    try:
        record_path = str(output_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        record_path = str(output_path)
    index["records"][str(payload["mode"])] = {
        "path": record_path,
        "sha256": _sha256(output_path),
        "created_at_utc": payload["created_at_utc"],
        "script_status": payload["script_status"],
        "process_exit_code": payload["process_exit_code"],
        "measurement_source_commit": payload.get("measurement_source_commit"),
        "actual_head": payload.get("source_provenance", {}).get("actual_head"),
        "raw_intervals_preserved": True,
        "generated_directly_by": PROFILER_SOURCE_PATH,
    }
    return _write_json(str(index_path), index)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Profile formal MG-SFB and H-MEPA models. No mode runs by default; "
            "select one explicitly and provide a real smm_cuda artifact directory."
        )
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=(
            "inference-fp32",
            "inference-amp",
            "training-fp32",
            "mac-diagnostics",
        ),
    )
    parser.add_argument("--smm-extension-dir", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument(
        "--raw-index-json",
        help="Optional machine-generated index updated after the raw JSON is written.",
    )
    parser.add_argument("--baseline-config", default=DEFAULT_BASELINE_CONFIG)
    parser.add_argument("--candidate-config", default=DEFAULT_CANDIDATE_CONFIG)
    parser.add_argument("--measurement-source-commit")
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--input-size", type=int, default=64)
    parser.add_argument("--gt-size", type=int, default=192)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--measured", type=int, default=20)
    parser.add_argument("--time-budget-seconds", type=float, default=1800.0)
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    for name in ("batch_size", "input_size", "gt_size", "warmup", "measured"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive.")
    if args.time_budget_seconds <= 0:
        raise ValueError("--time-budget-seconds must be positive.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    multiprocessing.freeze_support()
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(args)
    envelope: Dict[str, Any] = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "project_root": str(PROJECT_ROOT),
        "mode": args.mode,
        "configs": {
            "baseline": args.baseline_config,
            "candidate": args.candidate_config,
        },
    }
    try:
        declared_measurement_commit = args.measurement_source_commit or _git_head()
        provenance = validate_source_provenance(declared_measurement_commit)
        envelope["measurement_source_commit"] = declared_measurement_commit
        envelope["source_provenance"] = provenance
        runtime = configure_runtime(args.smm_extension_dir)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for formal H-MEPA profiling.")
        envelope["environment"] = _environment(runtime)
        if args.mode == "inference-fp32":
            envelope["measurement"] = run_inference(args, use_amp=False)
        elif args.mode == "inference-amp":
            envelope["measurement"] = run_inference(args, use_amp=True)
        elif args.mode == "training-fp32":
            envelope["measurement"] = run_training(args)
        else:
            envelope["measurement"] = run_mac_diagnostics(args, runtime)
        health_failures = measurement_health_failures(envelope["measurement"])
        envelope["health_failures"] = health_failures
        envelope["script_status"] = (
            "MEASUREMENT_HEALTH_FAILED" if health_failures else "COMPLETE"
        )
        envelope["process_exit_code"] = 2 if health_failures else 0
        output_path = _write_json(args.output_json, envelope)
        if args.raw_index_json:
            _write_raw_index(args.raw_index_json, output_path, envelope)
        print(
            json.dumps(
                {"status": envelope["script_status"], "output_json": str(output_path)}
            )
        )
        return int(envelope["process_exit_code"])
    except Exception as exception:
        envelope["script_status"] = (
            "SOURCE_MISMATCH"
            if isinstance(exception, SourceMismatchError)
            else "ERROR"
        )
        envelope["process_exit_code"] = 1
        envelope["error"] = {
            "type": type(exception).__name__,
            "message": str(exception),
        }
        output_path = _write_json(args.output_json, envelope)
        if args.raw_index_json:
            _write_raw_index(args.raw_index_json, output_path, envelope)
        print(
            json.dumps(
                {
                    "status": envelope["script_status"],
                    "output_json": str(output_path),
                    "error": envelope["error"],
                }
            ),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
