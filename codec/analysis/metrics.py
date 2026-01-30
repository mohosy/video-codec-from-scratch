"""
Quality metrics for video codec analysis.

Provides PSNR, SSIM, MSE, SAD, bitrate computation, compression ratio,
Bjontegaard Delta Rate, and a comprehensive QualityReport dataclass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import numpy as np


def compute_mse(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Compute Mean Squared Error between two arrays.

    Args:
        original: Reference array of any shape.
        reconstructed: Distorted array of same shape.

    Returns:
        Mean squared error as a float.
    """
    return float(np.mean((original.astype(np.float64) - reconstructed.astype(np.float64)) ** 2))


def compute_psnr(original: np.ndarray, reconstructed: np.ndarray, max_val: int = 255) -> float:
    """Compute Peak Signal-to-Noise Ratio in decibels.

    Formula: 10 * log10(MAX^2 / MSE).

    Args:
        original: Reference 2-D luma frame (H x W), dtype uint8 or similar.
        reconstructed: Distorted 2-D luma frame of the same shape.
        max_val: Maximum possible pixel value (255 for 8-bit).

    Returns:
        PSNR in dB.  Returns ``math.inf`` when MSE is zero.
    """
    mse = compute_mse(original, reconstructed)
    if mse == 0.0:
        return math.inf
    return 10.0 * math.log10((max_val ** 2) / mse)


def _gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """Create a 2-D Gaussian kernel for SSIM windowing.

    Args:
        size: Kernel side length (odd integer).
        sigma: Standard deviation of the Gaussian.

    Returns:
        Normalised 2-D kernel of shape (size, size).
    """
    coords = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    g = np.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    kernel = np.outer(g, g)
    return kernel / kernel.sum()


def _apply_window(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply a 2-D convolution (valid mode) using numpy only.

    Uses a simple sliding-window approach so we avoid scipy dependency.

    Args:
        image: 2-D float64 array.
        kernel: 2-D convolution kernel.

    Returns:
        Convolved array (valid region only).
    """
    kh, kw = kernel.shape
    ih, iw = image.shape
    oh, ow = ih - kh + 1, iw - kw + 1
    out = np.zeros((oh, ow), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * image[i:i + oh, j:j + ow]
    return out


def compute_ssim(
    original: np.ndarray,
    reconstructed: np.ndarray,
    window_size: int = 11,
    max_val: int = 255,
) -> float:
    """Compute the Structural Similarity Index (SSIM) between two frames.

    Implements the full SSIM formula with luminance, contrast, and structure
    components using Gaussian-weighted windows.

    SSIM(x, y) = (2*mu_x*mu_y + C1) * (2*sigma_xy + C2)
                 / ((mu_x^2 + mu_y^2 + C1) * (sigma_x^2 + sigma_y^2 + C2))

    Args:
        original: Reference 2-D luma frame.
        reconstructed: Distorted 2-D luma frame.
        window_size: Side length of the Gaussian window (default 11).
        max_val: Maximum pixel value (255 for 8-bit).

    Returns:
        Mean SSIM index as a float in [−1, 1] (typically near 1).
    """
    C1 = (0.01 * max_val) ** 2
    C2 = (0.03 * max_val) ** 2

    img1 = original.astype(np.float64)
    img2 = reconstructed.astype(np.float64)

    kernel = _gaussian_kernel(window_size, sigma=1.5)

    mu1 = _apply_window(img1, kernel)
    mu2 = _apply_window(img2, kernel)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = _apply_window(img1 * img1, kernel) - mu1_sq
    sigma2_sq = _apply_window(img2 * img2, kernel) - mu2_sq
    sigma12 = _apply_window(img1 * img2, kernel) - mu1_mu2

    numerator = (2.0 * mu1_mu2 + C1) * (2.0 * sigma12 + C2)
    denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)

    ssim_map = numerator / denominator
    return float(ssim_map.mean())


def compute_sad(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Sum of Absolute Differences.

    Args:
        a: First array.
        b: Second array of the same shape.

    Returns:
        SAD value.
    """
    return float(np.sum(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def compute_bitrate(total_bits: int, num_frames: int, fps: float) -> float:
    """Compute bitrate in bits per second.

    Args:
        total_bits: Total number of bits in the encoded stream.
        num_frames: Number of frames encoded.
        fps: Frames per second.

    Returns:
        Bitrate in bps.
    """
    if num_frames == 0 or fps == 0.0:
        return 0.0
    duration = num_frames / fps
    return total_bits / duration


def compute_compression_ratio(original_size: int, compressed_size: int) -> float:
    """Compute compression ratio.

    Args:
        original_size: Size of uncompressed data in bytes (or bits).
        compressed_size: Size of compressed data in the same unit.

    Returns:
        Compression ratio (>1 means compression achieved).
    """
    if compressed_size == 0:
        return math.inf
    return original_size / compressed_size


def compute_bd_rate(
    rate_psnr_a: Sequence[Tuple[float, float]],
    rate_psnr_b: Sequence[Tuple[float, float]],
) -> float:
    """Compute Bjontegaard Delta Rate between two RD curves.

    Uses cubic polynomial interpolation in the log-rate domain to estimate the
    average bitrate difference (%) between two rate-distortion curves.

    Each input is a sequence of (rate, psnr) points (at least 4).

    Args:
        rate_psnr_a: RD points for codec/config A — list of (rate, psnr).
        rate_psnr_b: RD points for codec/config B — list of (rate, psnr).

    Returns:
        BD-Rate in percent.  Negative means B is better (lower rate at same quality).
    """
    def _fit_cubic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Fit a cubic polynomial y = f(x) using least-squares (Vandermonde)."""
        V = np.vander(x, 4)
        coeffs, *_ = np.linalg.lstsq(V, y, rcond=None)
        return coeffs  # [a3, a2, a1, a0] highest degree first

    def _integrate_cubic(coeffs: np.ndarray, lo: float, hi: float) -> float:
        """Analytically integrate a cubic polynomial from lo to hi."""
        a, b, c, d = coeffs
        def F(t: float) -> float:
            return a * t**4 / 4 + b * t**3 / 3 + c * t**2 / 2 + d * t
        return F(hi) - F(lo)

    pts_a = sorted(rate_psnr_a, key=lambda p: p[1])  # sort by psnr
    pts_b = sorted(rate_psnr_b, key=lambda p: p[1])

    psnr_a = np.array([p[1] for p in pts_a])
    log_rate_a = np.log10(np.array([p[0] for p in pts_a]))
    psnr_b = np.array([p[1] for p in pts_b])
    log_rate_b = np.log10(np.array([p[0] for p in pts_b]))

    # Common PSNR range
    psnr_min = max(psnr_a.min(), psnr_b.min())
    psnr_max = min(psnr_a.max(), psnr_b.max())

    if psnr_max <= psnr_min:
        return 0.0

    coeffs_a = _fit_cubic(psnr_a, log_rate_a)
    coeffs_b = _fit_cubic(psnr_b, log_rate_b)

    int_a = _integrate_cubic(coeffs_a, psnr_min, psnr_max)
    int_b = _integrate_cubic(coeffs_b, psnr_min, psnr_max)

    avg_diff = (int_b - int_a) / (psnr_max - psnr_min)

    # Convert from log-rate difference to percentage
    bd_rate = (10.0 ** avg_diff - 1.0) * 100.0
    return bd_rate


@dataclass
class QualityReport:
    """Comprehensive quality report for an encoded video sequence.

    Attributes:
        per_frame_psnr: PSNR for each frame in dB.
        per_frame_ssim: SSIM for each frame.
        avg_psnr: Average PSNR across all frames.
        avg_ssim: Average SSIM across all frames.
        min_psnr: Minimum per-frame PSNR.
        max_psnr: Maximum per-frame PSNR.
        bitrate: Bitrate in bits per second.
        compression_ratio: Ratio of original to compressed size.
        bits_per_pixel: Average bits per pixel across the sequence.
    """

    per_frame_psnr: List[float] = field(default_factory=list)
    per_frame_ssim: List[float] = field(default_factory=list)
    avg_psnr: float = 0.0
    avg_ssim: float = 0.0
    min_psnr: float = 0.0
    max_psnr: float = 0.0
    bitrate: float = 0.0
    compression_ratio: float = 0.0
    bits_per_pixel: float = 0.0

    def compute_summary(self) -> None:
        """Recompute summary statistics from per-frame data."""
        if self.per_frame_psnr:
            finite = [p for p in self.per_frame_psnr if math.isfinite(p)]
            self.avg_psnr = float(np.mean(finite)) if finite else math.inf
            self.min_psnr = min(self.per_frame_psnr)
            self.max_psnr = max(self.per_frame_psnr)
        if self.per_frame_ssim:
            self.avg_ssim = float(np.mean(self.per_frame_ssim))
