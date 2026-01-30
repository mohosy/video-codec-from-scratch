"""Intra-frame (spatial) prediction for H.264-style video coding.

Intra prediction exploits spatial redundancy within a single frame by predicting
a block's pixel values from previously reconstructed neighboring samples. The
encoder selects the prediction mode that minimises a cost metric (SAD) and
transmits only the residual (original minus prediction) along with the chosen
mode index, achieving significant compression for regions with strong spatial
correlation such as edges, gradients, and flat areas.

References:
    ITU-T H.264 / ISO 14496-10, Section 8.3 — Intra prediction process.
"""

from __future__ import annotations

from enum import IntEnum
from functools import lru_cache
from typing import Dict, Optional, Tuple

import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Mode enumerations
# ---------------------------------------------------------------------------

class IntraMode(IntEnum):
    """H.264 4x4 luma intra prediction modes (Table 8-2)."""

    VERTICAL = 0
    HORIZONTAL = 1
    DC = 2
    DIAGONAL_DOWN_LEFT = 3
    DIAGONAL_DOWN_RIGHT = 4
    VERTICAL_RIGHT = 5
    HORIZONTAL_DOWN = 6
    VERTICAL_LEFT = 7
    HORIZONTAL_UP = 8


# String identifiers for the four 16x16 modes.
VERTICAL_16 = "VERTICAL_16"
HORIZONTAL_16 = "HORIZONTAL_16"
DC_16 = "DC_16"
PLANE_16 = "PLANE"

_INTRA_16x16_MODES = (VERTICAL_16, HORIZONTAL_16, DC_16, PLANE_16)


# ---------------------------------------------------------------------------
# 4x4 intra prediction (Section 8.3.1.2)
# ---------------------------------------------------------------------------

def intra_predict_4x4(
    mode: IntraMode,
    above_pixels: NDArray[np.float64],
    left_pixels: NDArray[np.float64],
    above_left_pixel: float,
) -> NDArray[np.float64]:
    """Generate a 4x4 predicted block for the given *mode*.

    Parameters
    ----------
    mode:
        One of the nine ``IntraMode`` values.
    above_pixels:
        Reconstructed samples immediately above the current block, shape ``(8,)``
        — indices 0..3 are directly above, 4..7 are the "above-right" samples
        used by diagonal modes.  When above-right samples are unavailable the
        caller should replicate ``above_pixels[3]``.
    left_pixels:
        Reconstructed samples to the left of the current block, shape ``(4,)``,
        ordered top-to-bottom.
    above_left_pixel:
        The single sample at the top-left diagonal corner.

    Returns
    -------
    numpy.ndarray
        Predicted block of shape ``(4, 4)`` with dtype ``float64``.

    Notes
    -----
    Each directional mode computes every output sample as a weighted average of
    specific neighbouring samples according to the displacement angle defined in
    the H.264 specification (Table 8-3).
    """

    A = above_pixels.astype(np.float64)
    L = left_pixels.astype(np.float64)
    P = float(above_left_pixel)

    pred = np.zeros((4, 4), dtype=np.float64)

    if mode == IntraMode.VERTICAL:
        # Each row is a copy of the above row.
        for y in range(4):
            pred[y, :] = A[:4]

    elif mode == IntraMode.HORIZONTAL:
        # Each column is a copy of the left column.
        for y in range(4):
            pred[y, :] = L[y]

    elif mode == IntraMode.DC:
        # Mean of above and left neighbours.
        dc = (np.sum(A[:4]) + np.sum(L[:4]) + 4) / 8.0
        pred[:] = dc

    elif mode == IntraMode.DIAGONAL_DOWN_LEFT:
        # 45-degree angle towards bottom-left from top-right.
        # pred[y][x] uses above samples shifted by (x + y).
        for y in range(4):
            for x in range(4):
                idx = x + y
                if idx == 6:
                    # Special case for bottom-right sample.
                    pred[y, x] = (A[6] + 3 * A[7] + 2) / 4.0
                else:
                    pred[y, x] = (A[idx] + 2 * A[idx + 1] + A[idx + 2] + 2) / 4.0

    elif mode == IntraMode.DIAGONAL_DOWN_RIGHT:
        # 45-degree angle towards bottom-right from top-left.
        # Build a unified reference: ref[i] for i in -4..4 mapped as:
        #   i < 0 -> L[-i-1],  i == 0 -> P,  i > 0 -> A[i-1]
        ref_ddr = np.zeros(13, dtype=np.float64)  # indices 0..12 represent -4..+8
        OFF = 4
        for i in range(4):
            ref_ddr[OFF - 1 - i] = L[i]   # ref[-1]=L[0], ref[-2]=L[1], ...
        ref_ddr[OFF] = P
        for i in range(8):
            ref_ddr[OFF + 1 + i] = A[i]
        for y in range(4):
            for x in range(4):
                idx = OFF + x - y  # maps diagonal offset to ref array
                pred[y, x] = (ref_ddr[idx - 1] + 2 * ref_ddr[idx] + ref_ddr[idx + 1] + 2) / 4.0

    elif mode == IntraMode.VERTICAL_RIGHT:
        # Approximately 26.6 degrees to the vertical (right-leaning).
        # Construct a 1-D reference array: [above_left, above0..above7]
        ref = np.concatenate(([P], A[:8]))  # ref[0]=P, ref[1]=A[0], ...
        for y in range(4):
            for x in range(4):
                zVR = 2 * x - y
                if zVR >= 0 and zVR % 2 == 0:
                    idx = x - (y >> 1)
                    pred[y, x] = (ref[idx] + ref[idx + 1] + 1) / 2.0
                elif zVR >= 0 and zVR % 2 != 0:
                    idx = x - (y >> 1)
                    pred[y, x] = (ref[idx - 1] + 2 * ref[idx] + ref[idx + 1] + 2) / 4.0
                elif zVR == -1:
                    pred[y, x] = (L[0] + 2 * P + A[0] + 2) / 4.0
                else:
                    # zVR < -1 (i.e. y > 2*x + 1)
                    idx = y - 2 * x - 2  # index into L, 0-based
                    pred[y, x] = (L[idx] + 2 * L[idx + 1] + L[idx + 2] + 2) / 4.0

    elif mode == IntraMode.HORIZONTAL_DOWN:
        # Approximately 26.6 degrees below horizontal.
        ref = np.concatenate(([P], L[:4]))  # ref[0]=P, ref[1]=L[0], ...
        for y in range(4):
            for x in range(4):
                zHD = 2 * y - x
                if zHD >= 0 and zHD % 2 == 0:
                    idx = y - (x >> 1)
                    pred[y, x] = (ref[idx] + ref[idx + 1] + 1) / 2.0
                elif zHD >= 0 and zHD % 2 != 0:
                    idx = y - (x >> 1)
                    pred[y, x] = (ref[idx - 1] + 2 * ref[idx] + ref[idx + 1] + 2) / 4.0
                elif zHD == -1:
                    pred[y, x] = (A[0] + 2 * P + L[0] + 2) / 4.0
                else:
                    idx = x - 2 * y - 2
                    pred[y, x] = (A[idx] + 2 * A[idx + 1] + A[idx + 2] + 2) / 4.0

    elif mode == IntraMode.VERTICAL_LEFT:
        # Approximately 26.6 degrees to the left of vertical.
        for y in range(4):
            for x in range(4):
                if y % 2 == 0:
                    idx = x + (y >> 1)
                    pred[y, x] = (A[idx] + A[idx + 1] + 1) / 2.0
                else:
                    idx = x + (y >> 1)
                    pred[y, x] = (A[idx] + 2 * A[idx + 1] + A[idx + 2] + 2) / 4.0

    elif mode == IntraMode.HORIZONTAL_UP:
        # Approximately 26.6 degrees above horizontal (upward-right).
        for y in range(4):
            for x in range(4):
                zHU = x + 2 * y
                if zHU <= 4:
                    idx = y + (x >> 1)
                    if zHU % 2 == 0:
                        pred[y, x] = (L[idx] + L[idx + 1] + 1) / 2.0
                    else:
                        pred[y, x] = (L[idx] + 2 * L[idx + 1] + L[idx + 2] + 2) / 4.0
                elif zHU == 5:
                    pred[y, x] = (L[2] + 3 * L[3] + 2) / 4.0
                else:
                    pred[y, x] = L[3]

    return pred


# ---------------------------------------------------------------------------
# 16x16 intra prediction (Section 8.3.3)
# ---------------------------------------------------------------------------

def intra_predict_16x16(
    mode: str,
    above_row: NDArray[np.float64],
    left_col: NDArray[np.float64],
    above_left: float,
) -> NDArray[np.float64]:
    """Generate a 16x16 predicted block for one of the four 16x16 modes.

    Parameters
    ----------
    mode:
        One of ``"VERTICAL_16"``, ``"HORIZONTAL_16"``, ``"DC_16"``, ``"PLANE"``.
    above_row:
        16 reconstructed samples directly above the macroblock, shape ``(16,)``.
    left_col:
        16 reconstructed samples to the left, top-to-bottom, shape ``(16,)``.
    above_left:
        The single corner sample (top-left diagonal).

    Returns
    -------
    numpy.ndarray
        Predicted block of shape ``(16, 16)`` with dtype ``float64``.

    Notes
    -----
    The *Plane* mode fits a first-order surface ``pred[y][x] = a + b*(x-7) +
    c*(y-7)`` using the boundary samples.  It is effective for smoothly varying
    regions such as gradients.
    """

    A = above_row.astype(np.float64)
    L = left_col.astype(np.float64)
    P = float(above_left)

    pred = np.zeros((16, 16), dtype=np.float64)

    if mode == VERTICAL_16:
        for y in range(16):
            pred[y, :] = A[:16]

    elif mode == HORIZONTAL_16:
        for y in range(16):
            pred[y, :] = L[y]

    elif mode == DC_16:
        dc = (np.sum(A[:16]) + np.sum(L[:16]) + 16) / 32.0
        pred[:] = dc

    elif mode == PLANE_16:
        # H.264 Plane prediction (Section 8.3.3.4).
        H = 0.0
        for i in range(1, 9):
            H += i * (A[7 + i] - A[7 - i])

        V = 0.0
        for j in range(1, 9):
            V += j * (L[7 + j] - L[7 - j])

        a16 = 16 * (A[15] + L[15])
        b = (5 * H + 32) >> 6 if isinstance(H, int) else int((5 * H + 32)) // 64
        c = (5 * V + 32) >> 6 if isinstance(V, int) else int((5 * V + 32)) // 64

        for y in range(16):
            for x in range(16):
                val = (a16 + b * (x - 7) + c * (y - 7) + 16) // 32
                pred[y, x] = np.clip(val, 0, 255)

    return pred


# ---------------------------------------------------------------------------
# IntraPredictor — mode decision
# ---------------------------------------------------------------------------

class IntraPredictor:
    """Rate-distortion mode decision engine for intra prediction.

    Evaluates all candidate prediction modes and selects the one that
    minimises the Sum of Absolute Differences (SAD) between the original
    block and the prediction.  A simple dictionary cache avoids redundant
    computation when the same neighbour context is encountered multiple
    times (e.g. during iterative RDO loops).
    """

    def __init__(self) -> None:
        self._cache_4x4: Dict[int, Tuple[IntraMode, NDArray[np.float64], float]] = {}
        self._cache_16x16: Dict[int, Tuple[str, NDArray[np.float64], float]] = {}

    # ----- helpers -----

    @staticmethod
    def _sad(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
        """Sum of Absolute Differences between two blocks."""
        return float(np.sum(np.abs(a - b)))

    @staticmethod
    def _cache_key(*arrays: object) -> int:
        """Produce a deterministic hash from numpy arrays and scalars."""
        parts: list[bytes] = []
        for arr in arrays:
            if isinstance(arr, np.ndarray):
                parts.append(arr.tobytes())
            else:
                parts.append(str(arr).encode())
        return hash(b"".join(parts))

    # ----- 4x4 mode decision -----

    def find_best_mode_4x4(
        self,
        original_block: NDArray[np.float64],
        above: NDArray[np.float64],
        left: NDArray[np.float64],
        above_left: float,
    ) -> Tuple[IntraMode, NDArray[np.float64], float]:
        """Evaluate all nine 4x4 intra modes and return the best.

        Parameters
        ----------
        original_block:
            The source luma block, shape ``(4, 4)``.
        above:
            Reference samples above the block, shape ``(8,)``.
        left:
            Reference samples to the left, shape ``(4,)``.
        above_left:
            Corner reference sample.

        Returns
        -------
        tuple[IntraMode, numpy.ndarray, float]
            ``(best_mode, predicted_block, sad_cost)``
        """

        key = self._cache_key(original_block, above, left, above_left)
        if key in self._cache_4x4:
            return self._cache_4x4[key]

        best_mode = IntraMode.DC
        best_pred = np.zeros((4, 4), dtype=np.float64)
        best_cost = float("inf")

        for mode in IntraMode:
            pred = intra_predict_4x4(mode, above, left, above_left)
            cost = self._sad(original_block.astype(np.float64), pred)
            if cost < best_cost:
                best_cost = cost
                best_mode = mode
                best_pred = pred

        result = (best_mode, best_pred, best_cost)
        self._cache_4x4[key] = result
        return result

    # ----- 16x16 mode decision -----

    def find_best_mode_16x16(
        self,
        original_block: NDArray[np.float64],
        above: NDArray[np.float64],
        left: NDArray[np.float64],
        above_left: float,
    ) -> Tuple[str, NDArray[np.float64], float]:
        """Evaluate all four 16x16 intra modes and return the best.

        Parameters
        ----------
        original_block:
            The source luma macroblock, shape ``(16, 16)``.
        above:
            Reference samples above the macroblock, shape ``(16,)``.
        left:
            Reference samples to the left, shape ``(16,)``.
        above_left:
            Corner reference sample.

        Returns
        -------
        tuple[str, numpy.ndarray, float]
            ``(best_mode_name, predicted_block, sad_cost)``
        """

        key = self._cache_key(original_block, above, left, above_left)
        if key in self._cache_16x16:
            return self._cache_16x16[key]

        best_mode = DC_16
        best_pred = np.zeros((16, 16), dtype=np.float64)
        best_cost = float("inf")

        for mode_name in _INTRA_16x16_MODES:
            pred = intra_predict_16x16(mode_name, above, left, above_left)
            cost = self._sad(original_block.astype(np.float64), pred)
            if cost < best_cost:
                best_cost = cost
                best_mode = mode_name
                best_pred = pred

        result = (best_mode, best_pred, best_cost)
        self._cache_16x16[key] = result
        return result

    def clear_cache(self) -> None:
        """Flush the internal prediction cache."""
        self._cache_4x4.clear()
        self._cache_16x16.clear()
