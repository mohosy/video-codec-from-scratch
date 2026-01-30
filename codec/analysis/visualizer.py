"""
ASCII / terminal visualization utilities for video codec analysis.

All rendering is pure-text — no external plotting libraries required.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

import numpy as np

# Character ramp from darkest (space) to brightest
_ASCII_RAMP = " .:-=+*#%@"


def render_frame_ascii(frame: np.ndarray, width: int = 80, height: int = 40) -> str:
    """Render a grayscale frame as ASCII art.

    Down-samples the frame to the target *width* x *height* and maps each
    pixel intensity to a character from a density ramp.

    Args:
        frame: 2-D numpy array (H x W), values in [0, 255].
        width: Output width in characters.
        height: Output height in characters.

    Returns:
        Multi-line string of ASCII art.
    """
    h, w = frame.shape[:2]
    img = frame.astype(np.float64)

    # Resize using nearest-neighbour sampling
    row_idx = (np.arange(height) * h / height).astype(int)
    col_idx = (np.arange(width) * w / width).astype(int)
    row_idx = np.clip(row_idx, 0, h - 1)
    col_idx = np.clip(col_idx, 0, w - 1)
    sampled = img[np.ix_(row_idx, col_idx)]

    # Map intensities to characters
    ramp_len = len(_ASCII_RAMP)
    indices = np.clip((sampled / 256.0 * ramp_len).astype(int), 0, ramp_len - 1)

    lines: list[str] = []
    for row in range(height):
        line = "".join(_ASCII_RAMP[indices[row, col]] for col in range(width))
        lines.append(line)
    return "\n".join(lines)


def render_motion_field(
    motion_vectors: np.ndarray,
    width: int,
    height: int,
    block_size: int = 16,
) -> str:
    """Render motion vectors as an ASCII arrow field.

    Args:
        motion_vectors: Array of shape (mb_rows, mb_cols, 2) with (dy, dx).
        width: Frame width in pixels.
        height: Frame height in pixels.
        block_size: Macroblock size in pixels.

    Returns:
        Multi-line string showing directional arrows per macroblock.
    """
    arrow_map = {
        (0, 0): ".",
        (0, 1): "\u2192",   # →
        (0, -1): "\u2190",  # ←
        (1, 0): "\u2193",   # ↓
        (-1, 0): "\u2191",  # ↑
        (1, 1): "\u2198",   # ↘
        (1, -1): "\u2199",  # ↙
        (-1, 1): "\u2197",  # ↗
        (-1, -1): "\u2196", # ↖
    }

    mb_rows, mb_cols = motion_vectors.shape[:2]
    lines: list[str] = []
    header = "+" + "---+" * mb_cols
    lines.append(header)
    for r in range(mb_rows):
        row_chars: list[str] = []
        for c in range(mb_cols):
            dy, dx = motion_vectors[r, c]
            # Classify direction
            sy = 0 if dy == 0 else (1 if dy > 0 else -1)
            sx = 0 if dx == 0 else (1 if dx > 0 else -1)
            arrow = arrow_map.get((sy, sx), "*")
            mag = int(min(np.sqrt(dy ** 2 + dx ** 2), 9))
            row_chars.append(f" {arrow}{mag}")
        lines.append("|" + "|".join(row_chars) + "|")
        lines.append(header)
    return "\n".join(lines)


def render_block_types(
    macroblocks: Any,
    width: int,
    height: int,
    block_size: int = 16,
) -> str:
    """Render macroblock type map (I / P / B / skip).

    Args:
        macroblocks: 2-D list/array of objects with a ``mb_type`` attribute
                     (string: 'I', 'P', 'B', or 'skip').
        width: Frame width in pixels.
        height: Frame height in pixels.
        block_size: Macroblock size.

    Returns:
        Multi-line string showing block type characters with box-drawing borders.
    """
    mb_rows = height // block_size
    mb_cols = width // block_size
    type_char = {"I": "I", "P": "P", "B": "B", "skip": "."}

    lines: list[str] = []
    border = "+" + "--+" * mb_cols
    lines.append(border)
    for r in range(mb_rows):
        row_str = "|"
        for c in range(mb_cols):
            try:
                mb = macroblocks[r][c]
                t = getattr(mb, "mb_type", str(mb))
            except (IndexError, TypeError):
                t = "?"
            ch = type_char.get(t, "?")
            row_str += f"{ch} |"
        lines.append(row_str)
        lines.append(border)
    return "\n".join(lines)


def render_qp_map(
    macroblocks: Any,
    width: int,
    height: int,
    block_size: int = 16,
) -> str:
    """Render QP distribution as a heatmap using characters.

    Lower QP (higher quality) uses lighter characters; higher QP uses darker.

    Args:
        macroblocks: 2-D list/array of objects with a ``qp`` attribute.
        width: Frame width in pixels.
        height: Frame height in pixels.
        block_size: Macroblock size.

    Returns:
        Multi-line heatmap string.
    """
    heat_chars = " .:;+=xX#@"
    mb_rows = height // block_size
    mb_cols = width // block_size

    lines: list[str] = []
    for r in range(mb_rows):
        row = ""
        for c in range(mb_cols):
            try:
                qp = getattr(macroblocks[r][c], "qp", int(macroblocks[r][c]))
            except (IndexError, TypeError):
                qp = 0
            idx = int(np.clip(qp / 51.0 * (len(heat_chars) - 1), 0, len(heat_chars) - 1))
            row += heat_chars[idx] * 2
        lines.append(row)
    return "\n".join(lines)


def render_residual_energy(
    macroblocks: Any,
    width: int,
    height: int,
    block_size: int = 16,
) -> str:
    """Render residual energy per block as a character heatmap.

    Args:
        macroblocks: 2-D list/array of objects with ``residual`` (np.ndarray).
        width: Frame width in pixels.
        height: Frame height in pixels.
        block_size: Macroblock size.

    Returns:
        Multi-line heatmap string.
    """
    heat = " .:-=+*#%@"
    mb_rows = height // block_size
    mb_cols = width // block_size

    # First pass: gather energies to normalize
    energies = np.zeros((mb_rows, mb_cols), dtype=np.float64)
    for r in range(mb_rows):
        for c in range(mb_cols):
            try:
                res = getattr(macroblocks[r][c], "residual", None)
                if res is not None:
                    energies[r, c] = float(np.sum(res.astype(np.float64) ** 2))
                else:
                    energies[r, c] = 0.0
            except (IndexError, TypeError):
                energies[r, c] = 0.0

    e_max = energies.max() if energies.max() > 0 else 1.0
    normed = energies / e_max

    lines: list[str] = []
    for r in range(mb_rows):
        row = ""
        for c in range(mb_cols):
            idx = int(np.clip(normed[r, c] * (len(heat) - 1), 0, len(heat) - 1))
            row += heat[idx] * 2
        lines.append(row)
    return "\n".join(lines)


def plot_rd_curve_ascii(
    rate_points: Sequence[float],
    psnr_points: Sequence[float],
    width: int = 60,
    height: int = 20,
) -> str:
    """Render an ASCII scatter-plot of a rate-distortion curve.

    Args:
        rate_points: Bitrate values (x-axis).
        psnr_points: PSNR values in dB (y-axis).
        width: Plot area width in characters.
        height: Plot area height in characters.

    Returns:
        Multi-line ASCII plot string with axes and labels.
    """
    if not rate_points or not psnr_points:
        return "(no data)"

    rates = np.array(rate_points, dtype=np.float64)
    psnrs = np.array(psnr_points, dtype=np.float64)

    r_min, r_max = float(rates.min()), float(rates.max())
    p_min, p_max = float(psnrs.min()), float(psnrs.max())

    # Prevent degenerate ranges
    if r_max == r_min:
        r_max = r_min + 1.0
    if p_max == p_min:
        p_max = p_min + 1.0

    canvas = [[" "] * width for _ in range(height)]

    # Plot points
    for r, p in zip(rates, psnrs):
        x = int((r - r_min) / (r_max - r_min) * (width - 1))
        y = int((p - p_min) / (p_max - p_min) * (height - 1))
        x = max(0, min(width - 1, x))
        y = max(0, min(height - 1, y))
        canvas[height - 1 - y][x] = "*"

    # Connect points (sorted by rate)
    order = np.argsort(rates)
    for k in range(len(order) - 1):
        i0, i1 = order[k], order[k + 1]
        x0 = int((rates[i0] - r_min) / (r_max - r_min) * (width - 1))
        y0 = int((psnrs[i0] - p_min) / (p_max - p_min) * (height - 1))
        x1 = int((rates[i1] - r_min) / (r_max - r_min) * (width - 1))
        y1 = int((psnrs[i1] - p_min) / (p_max - p_min) * (height - 1))
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for s in range(1, steps):
            xi = x0 + int((x1 - x0) * s / steps)
            yi = y0 + int((y1 - y0) * s / steps)
            xi = max(0, min(width - 1, xi))
            yi = max(0, min(height - 1, yi))
            if canvas[height - 1 - yi][xi] == " ":
                canvas[height - 1 - yi][xi] = "."

    # Build output
    lines: list[str] = []
    lines.append(f"  PSNR (dB)  Rate-Distortion Curve")
    lines.append(f"  {p_max:6.1f} |{''.join(canvas[0])}")
    for r in range(1, height - 1):
        pval = p_max - (p_max - p_min) * r / (height - 1)
        if r % 5 == 0:
            lines.append(f"  {pval:6.1f} |{''.join(canvas[r])}")
        else:
            lines.append(f"         |{''.join(canvas[r])}")
    lines.append(f"  {p_min:6.1f} |{''.join(canvas[-1])}")
    lines.append(f"         +{'-' * width}")
    lines.append(f"          {r_min:<10.0f}{' ' * (width - 20)}{r_max:>10.0f}")
    lines.append(f"          {'Bitrate (bps)':^{width}}")
    return "\n".join(lines)


def plot_psnr_per_frame_ascii(
    psnr_values: Sequence[float],
    width: int = 60,
    height: int = 15,
) -> str:
    """Render an ASCII line chart of per-frame PSNR.

    Args:
        psnr_values: PSNR per frame in dB.
        width: Chart width.
        height: Chart height.

    Returns:
        Multi-line ASCII chart string.
    """
    if not psnr_values:
        return "(no data)"

    vals = np.array(psnr_values, dtype=np.float64)
    # Replace inf with a large finite value for plotting
    finite_mask = np.isfinite(vals)
    if not np.any(finite_mask):
        return "(all infinite)"
    plot_vals = np.where(finite_mask, vals, np.max(vals[finite_mask]) + 5)

    v_min = float(plot_vals.min()) - 1.0
    v_max = float(plot_vals.max()) + 1.0
    n = len(plot_vals)

    canvas = [[" "] * width for _ in range(height)]

    for i, v in enumerate(plot_vals):
        x = int(i / max(n - 1, 1) * (width - 1))
        y = int((v - v_min) / (v_max - v_min) * (height - 1))
        x = max(0, min(width - 1, x))
        y = max(0, min(height - 1, y))
        canvas[height - 1 - y][x] = "*"

    lines: list[str] = []
    lines.append("  PSNR (dB)  Per-Frame Quality")
    for r in range(height):
        pval = v_max - (v_max - v_min) * r / (height - 1)
        if r % 4 == 0:
            lines.append(f"  {pval:6.1f} |{''.join(canvas[r])}")
        else:
            lines.append(f"         |{''.join(canvas[r])}")
    lines.append(f"         +{'-' * width}")
    lines.append(f"          0{' ' * (width - len(str(n)) - 1)}{n}")
    lines.append(f"          {'Frame number':^{width}}")
    return "\n".join(lines)
