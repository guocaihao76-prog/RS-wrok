import importlib.util
import json
import sys
import types
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image


SCRIPT = Path(__file__).parents[1] / "scripts" / "sr_erf.py"
SPEC = importlib.util.spec_from_file_location("sr_erf", SCRIPT)
sr_erf = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sr_erf)

ADAPTER_SCRIPT = Path(__file__).parents[1] / "scripts" / "sr_erf_comparative_models.py"
ADAPTER_SPEC = importlib.util.spec_from_file_location("sr_erf_comparative_models", ADAPTER_SCRIPT)
comparative_models = importlib.util.module_from_spec(ADAPTER_SPEC)
ADAPTER_SPEC.loader.exec_module(comparative_models)


def test_center_block_is_phase_neutral_and_centered():
    output = torch.arange(1 * 3 * 16 * 16, dtype=torch.float32).reshape(1, 3, 16, 16)
    expected = output[:, :, 6:10, 6:10].mean()
    assert torch.equal(sr_erf.select_sr_target(output, 4), expected)
    assert torch.equal(sr_erf.select_sr_target(output, 4, "center_pixel"), output[:, :, 8, 8].mean())


def test_gradient_energy_modes_and_invalid_mode():
    gradient = torch.tensor([[[[-2.0, 1.0]], [[3.0, -4.0]]]])
    assert torch.equal(sr_erf.gradient_energy(gradient, "absolute"), torch.tensor([[[5.0, 5.0]]]))
    assert torch.equal(sr_erf.gradient_energy(gradient, "positive"), torch.tensor([[[3.0, 1.0]]]))
    assert torch.equal(sr_erf.gradient_energy(gradient, "squared"), torch.tensor([[[13.0, 17.0]]]))
    with pytest.raises(ValueError):
        sr_erf.gradient_energy(gradient, "unknown")


def test_normalize_energy_rejects_zero_nonfinite_and_negative():
    assert np.isclose(sr_erf.normalize_energy(np.ones((3, 3))).sum(), 1.0)
    for value in (np.zeros((2, 2)), np.array([[np.nan]]), np.array([[-1.0]])):
        with pytest.raises(ValueError):
            sr_erf.normalize_energy(value)


def test_erf_metrics_order_and_concentration():
    energy = np.zeros((9, 9), dtype=np.float64)
    energy[4, 4] = 0.6
    energy[4, 5] = 0.2
    energy[0, 0] = 0.2
    metrics = sr_erf.compute_erf_metrics(energy)
    assert metrics["erf50_radius_px"] == 0
    assert metrics["erf80_radius_px"] <= metrics["erf90_radius_px"] <= metrics["erf95_radius_px"]
    assert 0 <= metrics["normalized_entropy"] <= 1


def test_extract_state_dict_nested_and_module_prefix():
    tensor = torch.ones(1)
    state = sr_erf.extract_state_dict({"outer": {"module.weight": tensor}}, "outer")
    assert list(state) == ["weight"]
    with pytest.raises(KeyError):
        sr_erf.extract_state_dict({"params": {}}, "params_ema")


def test_factory_model_loading_is_strict_and_records_checkpoint(tmp_path):
    module_path = tmp_path / "toy_factory.py"
    module_path.write_text(
        "import torch\n"
        "def build(channels=3):\n"
        "    return torch.nn.Conv2d(channels, channels, 1)\n",
        encoding="utf-8",
    )
    checkpoint = tmp_path / "toy.pth"
    reference = torch.nn.Conv2d(3, 3, 1)
    torch.save({"params_ema": reference.state_dict()}, checkpoint)
    entry = {
        "factory": "toy_factory:build",
        "python_paths": [str(tmp_path)],
        "checkpoint": str(checkpoint),
        "param_key": "params_ema",
        "strict": True,
    }
    model, record = sr_erf.build_model(entry, tmp_path, Path(__file__).parents[1])
    assert isinstance(model, torch.nn.Conv2d)
    assert record["missing_keys"] == [] and record["unexpected_keys"] == []
    assert record["checkpoint_sha256"] == sr_erf.sha256_file(checkpoint)

    bad_checkpoint = tmp_path / "bad.pth"
    torch.save({"params_ema": {"wrong": torch.ones(1)}}, bad_checkpoint)
    with pytest.raises(RuntimeError):
        sr_erf.build_model({**entry, "checkpoint": str(bad_checkpoint)}, tmp_path, Path(__file__).parents[1])


def test_external_state_wrapper_enforces_unprefixed_strict_loading():
    reference = torch.nn.Conv2d(3, 3, 1)
    wrapped = comparative_models.StrictExternalStateWrapper(torch.nn.Conv2d(3, 3, 1))
    incompatible = wrapped.load_state_dict(reference.state_dict(), strict=True)
    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []
    with pytest.raises(RuntimeError):
        wrapped.load_state_dict({"wrong": torch.ones(1)}, strict=True)


def test_fat_wrapper_is_differentiable_and_crops_padded_x4_output():
    class NearestX4(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.interpolate(x, scale_factor=4, mode="nearest")

    model = comparative_models.FATInferenceWrapper(NearestX4(), scale=4, multiple=12)
    x = torch.rand(1, 3, 64, 64, requires_grad=True)
    output = model(x)
    assert output.shape == (1, 3, 256, 256)
    output[..., 128:132, 128:132].mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_basicsr_config_model_loading_uses_registered_architecture(tmp_path, monkeypatch):
    class ToyArchitecture(torch.nn.Conv2d):
        def __init__(self, channels=3):
            super().__init__(channels, channels, 1)

    class Registry:
        @staticmethod
        def get(name):
            assert name == "ToyArchitecture"
            return ToyArchitecture

    basicsr = types.ModuleType("basicsr")
    basicsr.__path__ = []
    archs = types.ModuleType("basicsr.archs")
    utils = types.ModuleType("basicsr.utils")
    utils.__path__ = []
    registry = types.ModuleType("basicsr.utils.registry")
    registry.ARCH_REGISTRY = Registry()
    basicsr.archs = archs
    basicsr.utils = utils
    utils.registry = registry
    for name, module in {
        "basicsr": basicsr,
        "basicsr.archs": archs,
        "basicsr.utils": utils,
        "basicsr.utils.registry": registry,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    config = tmp_path / "model.yml"
    config.write_text("network_g:\n  type: ToyArchitecture\n  channels: 3\n", encoding="utf-8")
    checkpoint = tmp_path / "model.pth"
    torch.save({"params_ema": ToyArchitecture().state_dict()}, checkpoint)
    model, record = sr_erf.build_model(
        {"config": str(config), "checkpoint": str(checkpoint), "param_key": "params_ema"},
        tmp_path,
        Path(__file__).parents[1],
    )
    assert isinstance(model, ToyArchitecture)
    assert record["kind"] == "basicsr_config"
    assert record["architecture"] == "ToyArchitecture"


def test_model_label_selection_preserves_manifest_order_and_rejects_unknown():
    entries = [{"label": "RCAN"}, {"label": "SwinIR"}, {"label": "Ours"}]
    assert sr_erf.select_model_entries(entries, None) == entries
    selected = sr_erf.select_model_entries(entries, ["Ours", "RCAN"])
    assert [entry["label"] for entry in selected] == ["RCAN", "Ours"]
    with pytest.raises(ValueError, match="unknown model"):
        sr_erf.select_model_entries(entries, ["Missing"])


def test_measure_runtime_can_come_entirely_from_yaml_and_cli_overrides(tmp_path):
    manifest = {
        "runtime": {
            "data_root": "datasets/AID/val/LR",
            "image_list": None,
            "output_dir": "results/erf",
            "num_images": 100,
            "device": "cuda",
            "model_labels": ["Ours"],
        }
    }
    empty_args = Namespace(
        data_root=None, image_list=None, output_dir=None, num_images=None,
        device=None, model_label=None,
    )
    resolved = sr_erf.resolve_measure_runtime(empty_args, manifest, tmp_path)
    assert resolved["data_root"] == (tmp_path / "datasets/AID/val/LR").resolve()
    assert resolved["image_list"] is None
    assert resolved["output_dir"] == (tmp_path / "results/erf").resolve()
    assert resolved["num_images"] == 100
    assert resolved["device"] == "cuda"
    assert resolved["model_labels"] == ["Ours"]

    override_args = Namespace(
        data_root=str(tmp_path / "other"), image_list=None,
        output_dir=str(tmp_path / "out"), num_images=5,
        device="cpu", model_label=["SwinIR"],
    )
    overridden = sr_erf.resolve_measure_runtime(override_args, manifest, tmp_path)
    assert overridden["num_images"] == 5
    assert overridden["device"] == "cpu"
    assert overridden["model_labels"] == ["SwinIR"]


def test_measure_runtime_requires_data_and_output_paths(tmp_path):
    args = Namespace(
        data_root=None, image_list=None, output_dir=None, num_images=None,
        device=None, model_label=None,
    )
    with pytest.raises(ValueError, match="data_root"):
        sr_erf.resolve_measure_runtime(args, {}, tmp_path)


def test_measure_cli_accepts_manifest_only():
    args = sr_erf._parse_args(["measure", "--manifest", "models.yml"])
    assert args.manifest == "models.yml"
    assert args.data_root is None
    assert args.output_dir is None
    assert args.device is None


def test_measure_model_normalizes_each_sample(tmp_path):
    class NearestToy(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest")

    paths = []
    for index, value in enumerate((32, 224)):
        path = tmp_path / (str(index) + ".png")
        Image.fromarray(np.full((8, 8, 3), value, dtype=np.uint8)).save(path)
        paths.append(path)
    matrix, samples, result = sr_erf.measure_model(
        NearestToy(), paths, torch.device("cpu"), 8, 2,
        "center_block", "absolute"
    )
    assert np.isclose(matrix.sum(), 1.0)
    assert samples.shape == (2, 8, 8)
    assert np.allclose(samples.sum(axis=(1, 2)), 1.0)
    assert result["valid_samples"] == 2
    assert np.count_nonzero(matrix) == 4


def _write_measurement(root, label, matrix, images):
    slug = label.lower()
    npz = root / (slug + ".npz")
    np.savez_compressed(npz, energy=matrix)
    record = {
        "label": label,
        "protocol": {"scale": 4, "input_size": 5, "target_mode": "center_block", "gradient_mode": "absolute", "per_sample_normalization": "unit_l1_before_average"},
        "images": images,
        "matrix": {"path": npz.name, "aggregate_key": "energy", "sha256": sr_erf.sha256_file(npz)},
        "result": {"valid_samples": 1, "metrics": sr_erf.compute_erf_metrics(matrix)},
    }
    path = root / (slug + ".json")
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def test_plot_exports_vector_raster_and_summaries(tmp_path):
    images = [{"path": "a.png", "sha256": "abc"}]
    first = np.zeros((5, 5)); first[2, 2] = 1
    second = np.ones((5, 5))
    paths = [_write_measurement(tmp_path, "A", first, images), _write_measurement(tmp_path, "B", second, images)]
    outputs = sr_erf.plot_measurements(paths, tmp_path / "plot")
    assert {path.name for path in outputs} == {"erf_comparison.pdf", "erf_comparison.svg", "erf_comparison.png", "summary.csv", "summary.json"}
    assert all(path.stat().st_size > 0 for path in outputs)
    summary = json.loads((tmp_path / "plot" / "summary.json").read_text(encoding="utf-8"))
    assert summary["display"]["cmap"] == "YlGn"
    assert summary["display"]["model_label_position"] == "below_heatmap"
    assert summary["display"]["contour_drawn"] is False
    assert summary["display"]["frame_drawn"] is False


def test_plot_rejects_nonidentical_image_evidence(tmp_path):
    matrix = np.ones((5, 5))
    first = _write_measurement(tmp_path, "A", matrix, [{"path": "a", "sha256": "1"}])
    second = _write_measurement(tmp_path, "B", matrix, [{"path": "b", "sha256": "2"}])
    with pytest.raises(ValueError, match="identical image"):
        sr_erf.plot_measurements([first, second], tmp_path / "plot")


def test_plot_rejects_invalid_contour_level(tmp_path):
    with pytest.raises(ValueError, match="contour_level"):
        sr_erf.plot_measurements([], tmp_path / "plot", contour_level=1.0)
