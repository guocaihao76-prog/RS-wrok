"""Paper-faithful Local Attribution Map primitives for super-resolution.

The progressive Gaussian path and local gradient target follow Gu and Dong,
CVPR 2021, and the authors' LAM_Demo implementation.  This module contains no
model-loading or plotting policy so its numerical behavior can be tested alone.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import cv2
import numpy as np
import torch
from scipy import signal, stats


def isotropic_gaussian_kernel(size: int, sigma: float, epsilon: float = 1e-5) -> np.ndarray:
    if size <= 0 or size % 2 == 0:
        raise ValueError("Gaussian kernel size must be a positive odd integer.")
    if sigma < 0 or not np.isfinite(sigma):
        raise ValueError("Gaussian sigma must be finite and non-negative.")
    axis = np.arange(-size // 2 + 1.0, size // 2 + 1.0, dtype=np.float64)
    xx, yy = np.meshgrid(axis, axis)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * (sigma + epsilon) ** 2))
    kernel_sum = float(kernel.sum())
    if not np.isfinite(kernel_sum) or kernel_sum <= 0:
        raise ValueError("Gaussian kernel normalization failed.")
    return kernel / kernel_sum


def gaussian_blur_path(
    image_hwc: np.ndarray, fold: int, sigma: float, kernel_size: int
) -> Tuple[np.ndarray, np.ndarray]:
    image = np.asarray(image_hwc, dtype=np.float32)
    if image.ndim != 3 or image.shape[2] not in (1, 3):
        raise ValueError("image_hwc must have shape HxWx1 or HxWx3.")
    if fold <= 0:
        raise ValueError("fold must be positive.")
    sigmas = np.linspace(sigma, 0.0, fold + 1, dtype=np.float64)
    kernels = np.stack(
        [isotropic_gaussian_kernel(kernel_size, value) for value in sigmas], axis=0
    )
    height, width, channels = image.shape
    path = np.empty((fold, height, width, channels), dtype=np.float32)
    derivative = np.empty_like(path)
    for index in range(fold):
        path[index] = cv2.filter2D(image, -1, kernels[index + 1])
        tangent_kernel = (kernels[index + 1] - kernels[index]) * fold
        derivative[index] = cv2.filter2D(image, -1, tangent_kernel)
    path = np.moveaxis(path, 3, 1)
    derivative = np.moveaxis(derivative, 3, 1)
    if not np.isfinite(path).all() or not np.isfinite(derivative).all():
        raise ValueError("Gaussian blur path contains non-finite values.")
    return path, derivative


def _validated_roi(
    roi_xywh: Sequence[int], width: int, height: int
) -> Tuple[int, int, int, int]:
    if len(roi_xywh) != 4:
        raise ValueError("ROI must contain x, y, width, and height.")
    x, y, roi_width, roi_height = [int(value) for value in roi_xywh]
    if min(x, y) < 0 or min(roi_width, roi_height) <= 0:
        raise ValueError("ROI coordinates and size are invalid.")
    if x + roi_width > width or y + roi_height > height:
        raise ValueError("ROI extends beyond the local gradient map.")
    return x, y, roi_width, roi_height


def local_gradient_objective(
    sr: torch.Tensor, roi_xywh: Sequence[int]
) -> torch.Tensor:
    if sr.ndim != 4 or sr.shape[0] != 1:
        raise ValueError("SR output must have shape 1xCxHxW.")
    if sr.shape[-2] < 2 or sr.shape[-1] < 2:
        raise ValueError("SR output is too small for the high-frequency target.")
    vertical = (sr[:, :, :-1, :] - sr[:, :, 1:, :]).square()
    horizontal = (sr[:, :, :, :-1] - sr[:, :, :, 1:]).square()
    gradient = torch.sqrt(vertical[:, :, :, :-1] + horizontal[:, :, :-1, :])
    x, y, width, height = _validated_roi(
        roi_xywh, int(gradient.shape[-1]), int(gradient.shape[-2])
    )
    objective = gradient[:, :, y : y + height, x : x + width].sum()
    if not torch.isfinite(objective):
        raise ValueError("Local high-frequency objective is non-finite.")
    return objective


def path_gradient(
    model: torch.nn.Module,
    path_chw: np.ndarray,
    derivative_chw: np.ndarray,
    roi_xywh: Sequence[int],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    path = np.asarray(path_chw, dtype=np.float32)
    derivative = np.asarray(derivative_chw, dtype=np.float32)
    if path.shape != derivative.shape or path.ndim != 4:
        raise ValueError("Path and derivative must share fold x C x H x W shape.")
    if path.shape[0] == 0:
        raise ValueError("Path contains no integration points.")
    model.eval()
    accumulated = np.zeros_like(path[0], dtype=np.float64)
    final_sr = None
    for point, tangent in zip(path, derivative):
        sample = torch.from_numpy(point).unsqueeze(0).to(device=device, dtype=torch.float32)
        sample.requires_grad_(True)
        output = model(sample)
        if not isinstance(output, torch.Tensor):
            raise TypeError("SR model must return a tensor.")
        if not torch.isfinite(output).all():
            raise ValueError("SR output contains non-finite values.")
        objective = local_gradient_objective(output, roi_xywh)
        gradient = torch.autograd.grad(objective, sample, retain_graph=False)[0]
        if not torch.isfinite(gradient).all():
            raise ValueError("Input gradient contains non-finite values.")
        accumulated += gradient.detach().cpu().numpy()[0].astype(np.float64) * tangent
        final_sr = output.detach().cpu().numpy()[0].astype(np.float32)
    attribution = (accumulated / path.shape[0]).astype(np.float32)
    if not np.isfinite(attribution).all() or final_sr is None:
        raise ValueError("Integrated attribution is invalid.")
    return attribution, final_sr


def attribution_abs(attribution_chw: np.ndarray) -> np.ndarray:
    attribution = np.asarray(attribution_chw)
    if attribution.ndim != 3 or not np.isfinite(attribution).all():
        raise ValueError("Attribution must be a finite CxHxW array.")
    result = np.abs(attribution.sum(axis=0, dtype=np.float64))
    if not np.isfinite(result).all() or float(result.sum()) <= 0:
        raise ValueError("Absolute attribution has zero or non-finite mass.")
    return result


def gini_coefficient(values: np.ndarray) -> float:
    flattened = np.asarray(values, dtype=np.float64).reshape(-1)
    if flattened.size == 0 or not np.isfinite(flattened).all():
        raise ValueError("Gini input must be finite and non-empty.")
    if np.any(flattened < 0):
        raise ValueError("Gini input must be non-negative.")
    total = float(flattened.sum())
    if total <= 0:
        raise ValueError("Gini input must have positive mass.")
    sorted_values = np.sort(flattened)
    indices = np.arange(1, flattened.size + 1, dtype=np.float64)
    gini = float(
        np.sum((2.0 * indices - flattened.size - 1.0) * sorted_values)
        / (flattened.size * total)
    )
    return min(1.0, max(0.0, gini))


def diffusion_index(values: np.ndarray) -> float:
    return (1.0 - gini_coefficient(values)) * 100.0


def kde_density(values_2d: np.ndarray) -> np.ndarray:
    values = np.asarray(values_2d, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("KDE weights must be a finite non-negative 2D array.")
    if float(values.sum()) <= 0:
        raise ValueError("KDE weights have zero mass.")
    yy, xx = np.mgrid[0 : values.shape[0], 0 : values.shape[1]]
    coordinates = np.vstack([xx.reshape(-1), yy.reshape(-1)])
    estimator = stats.gaussian_kde(coordinates, weights=values.reshape(-1))
    # gaussian_kde evaluates a translation-invariant Gaussian at every source
    # and target pixel, which is O((HW)^2).  On a regular pixel lattice the
    # same weighted sum is an FFT convolution using the estimator's exact
    # covariance.  The omitted Gaussian normalization cancels below.
    offset_y, offset_x = np.mgrid[
        -(values.shape[0] - 1) : values.shape[0],
        -(values.shape[1] - 1) : values.shape[1],
    ]
    inverse = np.linalg.inv(estimator.covariance)
    exponent = -0.5 * inverse[0, 0] * offset_x ** 2
    exponent += -inverse[0, 1] * offset_x * offset_y
    exponent += -0.5 * inverse[1, 1] * offset_y ** 2
    kernel = np.exp(exponent)
    density = signal.fftconvolve(values, kernel, mode="same")
    maximum = float(density.max())
    if not np.isfinite(density).all() or maximum <= 0:
        raise ValueError("KDE computation failed.")
    return (density / maximum).astype(np.float32)
