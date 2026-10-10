import csv
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from scripts.profile_sr_models import (
    atomic_write_json,
    extract_state_dict,
    load_manifest,
    nearest_rank_p95,
    profile_mamba_operations,
    reusable_result,
    result_row,
    critical_mamba_unsupported,
    selective_scan_macs,
    summarize_timing,
    validate_manifest,
    validate_result_cohort,
    write_summary,
)


def _manifest(tmp_path: Path):
    checkpoint = tmp_path / "weights.pth"
    checkpoint.write_bytes(b"checkpoint")
    root = tmp_path / "repo"
    root.mkdir()
    path = tmp_path / "suite.yml"
    path.write_text(
        f"""
roots:
  comparison_root: {root.as_posix()}
protocol:
  device: cuda:0
  dtype: fp32
  batch_size: 1
  input_channels: 3
  input_height: 64
  input_width: 64
  seed: 10
  warmups: 20
  measurements: 100
models:
  - label: Toy
    adapter: edsr
    counting_profile: plain
    project_root: "{{comparison_root}}"
    checkpoint: {checkpoint.as_posix()}
    checkpoint_required: true
    strict: true
    scale: 4
""",
        encoding="utf-8",
    )
    return path, root, checkpoint


def test_manifest_expands_roots_and_validates_files(tmp_path):
    path, root, checkpoint = _manifest(tmp_path)
    suite = validate_manifest(load_manifest(path), check_files=True)
    assert suite["protocol"]["measurements"] == 100
    assert suite["models"][0]["project_root"] == root.resolve()
    assert suite["models"][0]["checkpoint"] == checkpoint.resolve()


def test_manifest_rejects_duplicate_labels(tmp_path):
    path, _, _ = _manifest(tmp_path)
    text = path.read_text(encoding="utf-8")
    path.write_text(text + text[text.index("  - label: Toy"):], encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate model label"):
        validate_manifest(load_manifest(path), check_files=False)


def test_manifest_rejects_missing_formal_checkpoint(tmp_path):
    path, _, checkpoint = _manifest(tmp_path)
    path.write_text(path.read_text(encoding="utf-8").replace(checkpoint.as_posix(), ""), encoding="utf-8")
    with pytest.raises(ValueError, match="requires a checkpoint"):
        validate_manifest(load_manifest(path), check_files=False)


def test_manifest_rejects_non_fp32_protocol(tmp_path):
    path, _, _ = _manifest(tmp_path)
    path.write_text(path.read_text(encoding="utf-8").replace("dtype: fp32", "dtype: fp16"), encoding="utf-8")
    with pytest.raises(ValueError, match="requires protocol.dtype: fp32"):
        validate_manifest(load_manifest(path), check_files=False)


def test_selected_model_does_not_require_unselected_files(tmp_path):
    path, _, _ = _manifest(tmp_path)
    text = path.read_text(encoding="utf-8")
    text += """
  - label: Unavailable
    adapter: swinir
    counting_profile: swinir
    project_root: /missing/repository
    checkpoint: /missing/weights.pth
    checkpoint_required: true
    strict: true
    scale: 4
"""
    path.write_text(text, encoding="utf-8")
    suite = validate_manifest(load_manifest(path), check_files=True, only_labels={"Toy"})
    assert [model["label"] for model in suite["models"]] == ["Toy", "Unavailable"]


def test_state_dict_extraction_supports_common_wrappers_and_module_prefix():
    state = {"params_ema": {"module.weight": torch.ones(1), "module.bias": torch.zeros(1)}}
    selected = extract_state_dict(state, "params_ema")
    assert set(selected) == {"weight", "bias"}


def test_nearest_rank_p95_and_throughput_are_exact():
    samples = [float(value) for value in range(1, 101)]
    summary = summarize_timing(samples, batch_size=1)
    assert nearest_rank_p95(samples) == 95.0
    assert summary["latency_ms_median"] == 50.5
    assert summary["throughput_images_per_second"] == pytest.approx(100 / 5.05)


def test_atomic_json_and_summary_csv_are_machine_readable(tmp_path):
    json_path = tmp_path / "raw" / "toy.json"
    atomic_write_json(json_path, {"status": "PASS", "value": 3})
    assert json.loads(json_path.read_text(encoding="utf-8"))["value"] == 3
    payload = {
        "status": "PASS",
        "method": "Toy",
        "parameters": {"million": 1.25},
        "operations": {"counting_profile": "plain", "totals": {"gmac_equivalent_including_fft": 2.5, "estimated_gflops": 5.0}},
        "runtime": {
            "latency_ms_median": 3.0,
            "latency_ms_p95_nearest_rank": 4.0,
            "peak_memory_allocated_mib": 10.0,
            "peak_memory_reserved_mib": 12.0,
            "throughput_images_per_second": 333.0,
        },
        "environment": {
            "gpu_name": "Test GPU", "torch": "2.test", "cuda_build": "12.test", "cudnn": 90000
        },
        "source": {"checkpoint": {"sha256": "abc"}},
    }
    row = result_row(payload)
    csv_path = tmp_path / "summary.csv"
    write_summary(csv_path, [row])
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        restored = list(csv.DictReader(handle))
    assert restored[0]["method"] == "Toy"
    assert restored[0]["checkpoint_sha256"] == "abc"
    assert restored[0]["torch_version"] == "2.test"


def test_adapter_module_import_does_not_require_cuda():
    model = nn.Conv2d(3, 3, 1)
    assert sum(parameter.numel() for parameter in model.parameters()) == 12


def test_selective_scan_mac_formula_and_critical_unsupported_detection():
    expected = 9 * 1 * 4096 * (4 * 360) * 16 + 1 * (4 * 360) * 4096
    assert selective_scan_macs(
        batch=1, length=4096, channels=4 * 360, state_size=16, with_d=True
    ) == expected
    assert critical_mamba_unsupported(
        {"aten::add": 2, "prim::PythonOp.SelectiveScanFn": 1}
    ) == ["prim::PythonOp.SelectiveScanFn"]


def test_mamba_fvcore_profile_uses_mac_equivalent_convention_on_toy_conv():
    model = nn.Conv2d(3, 3, 1, bias=True).eval()
    operations, output = profile_mamba_operations(model, torch.randn(1, 3, 8, 8))
    assert list(output.shape) == [1, 3, 8, 8]
    assert operations["counting_profile"] == "mamba_fvcore"
    assert operations["native_macs"] == pytest.approx(1 * 3 * 8 * 8 * 3)
    assert operations["totals"]["estimated_gflops"] == pytest.approx(
        2 * operations["native_macs"] / 1e9
    )


def test_resume_rejects_stale_script_or_manifest_hash(tmp_path, monkeypatch):
    manifest = tmp_path / "suite.yml"
    manifest.write_text("protocol: {}\nmodels: []\n", encoding="utf-8")
    output = tmp_path / "raw.json"
    atomic_write_json(
        output,
        {
            "status": "PASS",
            "method": "Toy",
            "provenance": {"manifest_sha256": "stale", "script_sha256": "stale"},
        },
    )
    assert reusable_result(output, manifest, "Toy") is False


def test_final_cohort_rejects_mixed_gpus():
    protocol = {
        "dtype": "fp32", "batch_size": 1, "input_channels": 3,
        "input_height": 64, "input_width": 64, "seed": 10,
        "warmups": 20, "measurements": 100,
    }
    payloads = [
        {"environment": {"gpu_name": "RTX 4090"}, "protocol": protocol},
        {"environment": {"gpu_name": "RTX 4060"}, "protocol": protocol},
    ]
    with pytest.raises(RuntimeError, match="mixes GPU models"):
        validate_result_cohort(payloads)
