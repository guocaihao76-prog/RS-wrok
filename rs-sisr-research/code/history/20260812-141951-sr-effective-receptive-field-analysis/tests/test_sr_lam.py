import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from scipy import stats


ROOT = Path(__file__).parents[1]


def load_script(name, relative_path):
    specification = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


lam = load_script("sr_lam_core", "scripts/sr_lam_core.py")


def load_cli():
    return load_script("sr_lam", "scripts/sr_lam.py")


def test_gaussian_kernel_and_progressive_path_are_finite_and_normalized():
    kernel = lam.isotropic_gaussian_kernel(5, 1.2)
    assert kernel.shape == (5, 5)
    assert np.isclose(kernel.sum(), 1.0)
    image = np.zeros((9, 11, 3), np.float32)
    image[4, 5] = 1
    path, derivative = lam.gaussian_blur_path(image, 50, 1.2, 5)
    assert path.shape == derivative.shape == (50, 3, 9, 11)
    assert np.isfinite(path).all() and np.isfinite(derivative).all()


def test_local_gradient_objective_matches_manual_roi_sum():
    sr = torch.arange(432, dtype=torch.float32).reshape(1, 3, 12, 12)
    dy = (sr[:, :, :-1] - sr[:, :, 1:]).square()
    dx = (sr[:, :, :, :-1] - sr[:, :, :, 1:]).square()
    gradient = torch.sqrt(dy[:, :, :, :-1] + dx[:, :, :-1, :])
    actual = lam.local_gradient_objective(sr, (4, 3, 4, 4))
    assert torch.equal(actual, gradient[:, :, 3:7, 4:8].sum())


def test_diffusion_index_matches_direct_gini_definition():
    values = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
    direct = np.abs(values[:, None] - values[None, :]).sum() / (
        2 * values.size ** 2 * values.mean()
    )
    assert np.isclose(lam.gini_coefficient(values), direct)
    assert np.isclose(lam.diffusion_index(values), (1 - direct) * 100)
    assert np.isclose(lam.diffusion_index(np.ones(16)), 100.0)


def test_zero_negative_or_nonfinite_attribution_is_rejected():
    invalid = (
        np.zeros((4, 4)),
        np.array([[-1.0, 2.0]]),
        np.array([[np.nan]]),
        np.array([[np.inf]]),
    )
    for values in invalid:
        with pytest.raises(ValueError):
            lam.diffusion_index(values)


def test_attribution_abs_sums_channels_before_absolute_value():
    attribution = np.array([[[1.0]], [[-0.25]], [[0.5]]], dtype=np.float32)
    assert np.array_equal(lam.attribution_abs(attribution), np.array([[1.25]]))


def test_fft_kde_matches_direct_scipy_evaluation():
    values = np.arange(1, 21, dtype=np.float64).reshape(4, 5)
    actual = lam.kde_density(values)
    yy, xx = np.mgrid[0:4, 0:5]
    coordinates = np.vstack([xx.reshape(-1), yy.reshape(-1)])
    expected = stats.gaussian_kde(coordinates, weights=values.reshape(-1))(coordinates).reshape(4, 5)
    expected /= expected.max()
    assert np.allclose(actual, expected, rtol=1e-6, atol=1e-7)


def test_prepare_hr_lr_crops_to_scale_and_downsamples_once(tmp_path):
    sr_lam = load_cli()
    source = np.arange(17 * 19 * 3, dtype=np.uint8).reshape(17, 19, 3)
    path = tmp_path / "sample.png"
    Image.fromarray(source).save(path)
    lr, hr = sr_lam.prepare_hr_lr(path, scale=4)
    assert hr.shape == (16, 16, 3)
    assert lr.shape == (4, 4, 3)
    expected = np.asarray(
        Image.fromarray(source[:16, :16]).resize((4, 4), Image.Resampling.BICUBIC)
    )
    assert np.array_equal(lr, expected)


def test_official_lam_display_uses_white_red_palette_and_input_blend():
    sr_lam = load_cli()
    values = np.array([[0.0, 1.0]], dtype=np.float32)
    colors = sr_lam._official_lam_colors(values)
    assert np.all(colors[0, 0] > 0.99)
    assert colors[0, 1, 0] > colors[0, 1, 1]
    lr = np.zeros((1, 2, 3), dtype=np.uint8)
    contribution = sr_lam._area_of_contribution(lr, values)
    assert np.allclose(contribution, 0.6 * colors, atol=1e-7)


def test_validate_roi_requires_scale_alignment_and_bounds():
    sr_lam = load_cli()
    sr_lam.validate_roi((4, 8, 32, 32), (64, 64, 3), scale=4)
    for roi in ((1, 8, 32, 32), (4, 8, 31, 32), (-4, 8, 32, 32), (40, 40, 32, 32)):
        with pytest.raises(ValueError):
            sr_lam.validate_roi(roi, (64, 64, 3), scale=4)


def test_formal_manifest_has_exact_protocol_cases_and_models():
    sr_lam = load_cli()
    manifest = sr_lam.load_manifest(ROOT / "options/analysis/sr_lam_models.yml")
    assert manifest["runtime"]["model_labels"] == ["SwinIR", "RGT", "FAT", "Ours"]
    assert manifest["protocol"] == {
        "scale": 4,
        "fold": 50,
        "sigma": 1.2,
        "kernel_size": 5,
        "seed": 10,
    }
    assert [(case["label"], case["roi_xywh"]) for case in manifest["cases"]] == [
        ("airport_102", [360, 180, 32, 32]),
        ("parking_104", [108, 328, 32, 32]),
        ("playground_104", [216, 200, 32, 32]),
    ]
    assert [entry["label"] for entry in manifest["models"]] == [
        "SwinIR", "RGT", "FAT", "Ours"
    ]
    assert len({entry["slug"] for entry in manifest["models"]}) == 4
    assert all(entry["strict"] is True for entry in manifest["models"])
