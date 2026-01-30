"""Inter-frame motion estimation and compensation.

Inter prediction exploits *temporal* redundancy between successive frames.  A
motion estimator searches a reference frame for the block that best matches the
current block, producing a motion vector (MV).  The motion compensator then
reconstructs the predicted block by fetching (and possibly interpolating) pixels
from the reference frame at the location indicated by the MV.  Only the residual
(original minus prediction) and the MV are transmitted, which is far cheaper
than coding the block directly for typical video content.

This module provides:
* Multiple search algorithms (full, diamond, hexagonal, hierarchical).
* Sub-pixel motion compensation with 6-tap half-pel and bilinear quarter-pel
  interpolation filters matching H.264 (Section 8.4.2.2).
* SAD and SATD (Hadamard) cost metrics.
* Bidirectional (B-frame) prediction.

References:
    ITU-T H.264 / ISO 14496-10, Sections 8.4.1 – 8.4.2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple

import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Cost metrics
# ---------------------------------------------------------------------------

def compute_sad(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """Sum of Absolute Differences between two equal-shaped blocks.

    SAD is the simplest distortion metric and is used as the primary cost
    function in motion estimation due to its low computational complexity.

    Parameters
    ----------
    a, b:
        Blocks of identical shape.

    Returns
    -------
    float
        Non-negative scalar cost.
    """
    return float(np.sum(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def _hadamard_4x4() -> NDArray[np.float64]:
    """Return the 4x4 Hadamard matrix (normalisation-free)."""
    H2 = np.array([[1, 1], [1, -1]], dtype=np.float64)
    return np.kron(H2, H2)


_H4 = _hadamard_4x4()


def compute_satd(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """Sum of Absolute Transformed Differences using a 4x4 Hadamard transform.

    SATD provides a better approximation of the true rate-distortion cost than
    SAD because it partially accounts for the energy compaction that the
    transform stage will later achieve.  The Hadamard transform is used instead
    of a full DCT for speed.

    For blocks larger than 4x4, the function partitions them into non-
    overlapping 4x4 sub-blocks and accumulates the SATD of each.

    Parameters
    ----------
    a, b:
        Blocks of identical shape whose dimensions are multiples of 4.

    Returns
    -------
    float
        Non-negative scalar cost.
    """
    diff = a.astype(np.float64) - b.astype(np.float64)
    h, w = diff.shape
    total = 0.0
    for y in range(0, h, 4):
        for x in range(0, w, 4):
            block = diff[y:y + 4, x:x + 4]
            if block.shape != (4, 4):
                # Fall back to SAD for non-4-aligned remainders.
                total += float(np.sum(np.abs(block)))
                continue
            transformed = _H4 @ block @ _H4.T
            total += float(np.sum(np.abs(transformed)))
    return total


# ---------------------------------------------------------------------------
# MotionVector dataclass
# ---------------------------------------------------------------------------

@dataclass
class MotionVector:
    """A displacement vector pointing into a reference frame.

    Attributes
    ----------
    dx : float
        Horizontal displacement in pixels.  Half-pel precision is represented
        by values such as ``0.5``, ``-1.5``, etc.
    dy : float
        Vertical displacement in pixels (same precision as *dx*).
    sad : float
        The SAD cost associated with this vector.
    reference_idx : int
        Index into the reference picture list (0 for the most recent).
    """

    dx: float = 0.0
    dy: float = 0.0
    sad: float = float("inf")
    reference_idx: int = 0


# ---------------------------------------------------------------------------
# MotionEstimator
# ---------------------------------------------------------------------------

class MotionEstimator:
    """Block-matching motion estimation with multiple search strategies.

    Parameters
    ----------
    block_size : int
        Side length of the square block (default 16 for a macroblock).
    """

    def __init__(self, block_size: int = 16) -> None:
        self.block_size = block_size

    # ---- internal helpers ----

    def _get_block(
        self,
        frame: NDArray[np.float64],
        x: int,
        y: int,
    ) -> Optional[NDArray[np.float64]]:
        """Extract a block from *frame* at pixel position ``(x, y)``.

        Returns ``None`` if the block would extend beyond the frame boundary.
        """
        h, w = frame.shape[:2]
        bs = self.block_size
        if x < 0 or y < 0 or x + bs > w or y + bs > h:
            return None
        return frame[y:y + bs, x:x + bs].astype(np.float64)

    def _eval_candidate(
        self,
        current_block: NDArray[np.float64],
        reference_frame: NDArray[np.float64],
        cx: int,
        cy: int,
    ) -> float:
        """Return SAD for candidate position ``(cx, cy)``, or inf if OOB."""
        ref_block = self._get_block(reference_frame, cx, cy)
        if ref_block is None:
            return float("inf")
        return compute_sad(current_block, ref_block)

    # ---- search algorithms ----

    def full_search(
        self,
        current_block: NDArray[np.float64],
        reference_frame: NDArray[np.float64],
        bx: int,
        by: int,
        search_range: int = 16,
    ) -> MotionVector:
        """Exhaustive (brute-force) full-search motion estimation.

        Every integer-pel position within ``[-search_range, +search_range]`` of
        the block origin ``(bx, by)`` is evaluated.  Complexity is
        ``O((2*search_range+1)^2)``.

        Parameters
        ----------
        current_block : ndarray
            The block to match, shape ``(block_size, block_size)``.
        reference_frame : ndarray
            The reference picture (2-D luma plane).
        bx, by : int
            Top-left pixel coordinates of the current block in the current frame.
        search_range : int
            Maximum displacement in each direction.

        Returns
        -------
        MotionVector
        """
        best = MotionVector()
        cur = current_block.astype(np.float64)

        for dy in range(-search_range, search_range + 1):
            for dx in range(-search_range, search_range + 1):
                cx, cy = bx + dx, by + dy
                cost = self._eval_candidate(cur, reference_frame, cx, cy)
                if cost < best.sad:
                    best = MotionVector(dx=float(dx), dy=float(dy), sad=cost)

        return best

    def diamond_search(
        self,
        current_block: NDArray[np.float64],
        reference_frame: NDArray[np.float64],
        bx: int,
        by: int,
        search_range: int = 32,
    ) -> MotionVector:
        """Diamond search (DS) motion estimation.

        Uses a large diamond pattern (LDSP) for coarse search and switches to a
        small diamond pattern (SDSP) for refinement once the centre of the LDSP
        is the best point.  Typical speed-up over full search is 10-50x.

        Parameters
        ----------
        current_block, reference_frame, bx, by :
            Same as :meth:`full_search`.
        search_range : int
            Bounds the search area; if the search wanders beyond this range it
            is clamped.

        Returns
        -------
        MotionVector
        """
        cur = current_block.astype(np.float64)

        # Large diamond step pattern (Manhattan distance = 2).
        LDSP = [(0, -2), (-1, -1), (1, -1), (-2, 0), (2, 0),
                (-1, 1), (1, 1), (0, 2), (0, 0)]
        # Small diamond step pattern (Manhattan distance = 1).
        SDSP = [(0, -1), (-1, 0), (1, 0), (0, 1), (0, 0)]

        cx, cy = 0, 0  # current centre offset
        best_cost = self._eval_candidate(cur, reference_frame, bx, by)
        best_dx, best_dy = 0, 0

        for _ in range(search_range):
            # --- large diamond ---
            found_better = False
            for pdx, pdy in LDSP:
                ndx, ndy = cx + pdx, cy + pdy
                if abs(ndx) > search_range or abs(ndy) > search_range:
                    continue
                cost = self._eval_candidate(cur, reference_frame, bx + ndx, by + ndy)
                if cost < best_cost:
                    best_cost = cost
                    best_dx, best_dy = ndx, ndy
                    found_better = True

            if (best_dx, best_dy) == (cx, cy):
                # Centre is best — refine with small diamond.
                for pdx, pdy in SDSP:
                    ndx, ndy = cx + pdx, cy + pdy
                    if abs(ndx) > search_range or abs(ndy) > search_range:
                        continue
                    cost = self._eval_candidate(cur, reference_frame, bx + ndx, by + ndy)
                    if cost < best_cost:
                        best_cost = cost
                        best_dx, best_dy = ndx, ndy
                break
            else:
                cx, cy = best_dx, best_dy

        return MotionVector(dx=float(best_dx), dy=float(best_dy), sad=best_cost)

    def hexagonal_search(
        self,
        current_block: NDArray[np.float64],
        reference_frame: NDArray[np.float64],
        bx: int,
        by: int,
    ) -> MotionVector:
        """Hexagon-based search (HEXBS) motion estimation.

        A hexagonal pattern covers six points and is more isotropic than the
        diamond.  When the centre of the hexagon is the best point the
        algorithm refines with a small diamond pattern.

        Returns
        -------
        MotionVector
        """
        cur = current_block.astype(np.float64)
        MAX_ITER = 64
        SEARCH_RANGE = 64

        # Hexagonal pattern (radius ~2).
        HEX = [(-2, 0), (-1, -2), (1, -2), (2, 0), (1, 2), (-1, 2), (0, 0)]
        SDSP = [(0, -1), (-1, 0), (1, 0), (0, 1), (0, 0)]

        cx, cy = 0, 0
        best_cost = self._eval_candidate(cur, reference_frame, bx, by)
        best_dx, best_dy = 0, 0

        for _ in range(MAX_ITER):
            for pdx, pdy in HEX:
                ndx, ndy = cx + pdx, cy + pdy
                if abs(ndx) > SEARCH_RANGE or abs(ndy) > SEARCH_RANGE:
                    continue
                cost = self._eval_candidate(cur, reference_frame, bx + ndx, by + ndy)
                if cost < best_cost:
                    best_cost = cost
                    best_dx, best_dy = ndx, ndy

            if (best_dx, best_dy) == (cx, cy):
                # Refine with small diamond.
                for pdx, pdy in SDSP:
                    ndx, ndy = cx + pdx, cy + pdy
                    cost = self._eval_candidate(cur, reference_frame, bx + ndx, by + ndy)
                    if cost < best_cost:
                        best_cost = cost
                        best_dx, best_dy = ndx, ndy
                break
            else:
                cx, cy = best_dx, best_dy

        return MotionVector(dx=float(best_dx), dy=float(best_dy), sad=best_cost)

    def hierarchical_search(
        self,
        current_block: NDArray[np.float64],
        reference_frame: NDArray[np.float64],
        bx: int,
        by: int,
    ) -> MotionVector:
        """Multi-resolution (hierarchical) motion estimation.

        1. Downsample both the current block and reference frame by 2x.
        2. Run a diamond search at the coarse level.
        3. Scale the coarse MV by 2 and refine at full resolution with a small
           diamond around the projected position.

        This strategy significantly reduces computation for large search ranges
        while still achieving near-optimal accuracy.

        Returns
        -------
        MotionVector
        """
        cur = current_block.astype(np.float64)
        ref = reference_frame.astype(np.float64)

        # --- coarse level (2x downsampled) ---
        def downsample(img: NDArray[np.float64]) -> NDArray[np.float64]:
            h, w = img.shape[:2]
            h2, w2 = h // 2, w // 2
            return (
                img[0:h2 * 2:2, 0:w2 * 2:2]
                + img[1:h2 * 2:2, 0:w2 * 2:2]
                + img[0:h2 * 2:2, 1:w2 * 2:2]
                + img[1:h2 * 2:2, 1:w2 * 2:2]
            ) / 4.0

        bs = self.block_size
        coarse_bs = bs // 2
        if coarse_bs < 4:
            # Block too small to downsample; fall back to diamond search.
            return self.diamond_search(cur, ref, bx, by)

        ref_coarse = downsample(ref)
        cur_coarse = downsample(cur)

        coarse_est = MotionEstimator(block_size=coarse_bs)
        coarse_mv = coarse_est.diamond_search(
            cur_coarse, ref_coarse, bx // 2, by // 2, search_range=16
        )

        # --- fine level refinement ---
        init_dx = int(round(coarse_mv.dx * 2))
        init_dy = int(round(coarse_mv.dy * 2))

        best_cost = float("inf")
        best_dx, best_dy = init_dx, init_dy

        REFINE_RANGE = 4
        for dy in range(-REFINE_RANGE, REFINE_RANGE + 1):
            for dx in range(-REFINE_RANGE, REFINE_RANGE + 1):
                ndx, ndy = init_dx + dx, init_dy + dy
                cost = self._eval_candidate(cur, ref, bx + ndx, by + ndy)
                if cost < best_cost:
                    best_cost = cost
                    best_dx, best_dy = ndx, ndy

        return MotionVector(dx=float(best_dx), dy=float(best_dy), sad=best_cost)

    # ---- dispatcher ----

    def estimate(
        self,
        current_block: NDArray[np.float64],
        reference_frame: NDArray[np.float64],
        bx: int,
        by: int,
        method: Literal["full", "diamond", "hexagonal", "hierarchical"] = "diamond",
    ) -> MotionVector:
        """Dispatch to the requested search algorithm.

        Parameters
        ----------
        method : str
            One of ``"full"``, ``"diamond"``, ``"hexagonal"``, ``"hierarchical"``.

        Returns
        -------
        MotionVector
        """
        dispatch = {
            "full": self.full_search,
            "diamond": self.diamond_search,
            "hexagonal": self.hexagonal_search,
            "hierarchical": self.hierarchical_search,
        }
        fn = dispatch.get(method)
        if fn is None:
            raise ValueError(
                f"Unknown search method '{method}'. "
                f"Choose from {list(dispatch.keys())}."
            )
        return fn(current_block, reference_frame, bx, by)


# ---------------------------------------------------------------------------
# MotionCompensator
# ---------------------------------------------------------------------------

class MotionCompensator:
    """Reconstruct predicted blocks from reference frames using motion vectors.

    Supports integer-pel, half-pel (6-tap FIR), and quarter-pel (bilinear)
    interpolation consistent with H.264/AVC.
    """

    # H.264 6-tap FIR filter coefficients for half-pel interpolation.
    _FIR_TAPS: NDArray[np.float64] = np.array(
        [1, -5, 20, 20, -5, 1], dtype=np.float64
    )
    _FIR_NORM: float = 32.0

    def compensate(
        self,
        reference_frame: NDArray[np.float64],
        motion_vector: MotionVector,
        bx: int,
        by: int,
        block_size: int = 16,
    ) -> NDArray[np.float64]:
        """Fetch the predicted block from *reference_frame* at the MV location.

        Automatically selects integer, half-pel, or quarter-pel interpolation
        depending on the fractional part of the motion vector.

        Parameters
        ----------
        reference_frame : ndarray
            The decoded reference picture (2-D luma plane).
        motion_vector : MotionVector
            Displacement to apply.
        bx, by : int
            Top-left coordinates of the current block.
        block_size : int
            Side length of the square block.

        Returns
        -------
        ndarray
            Predicted block, shape ``(block_size, block_size)``.
        """
        ref = reference_frame.astype(np.float64)
        target_x = bx + motion_vector.dx
        target_y = by + motion_vector.dy

        frac_x = target_x - int(target_x)
        frac_y = target_y - int(target_y)

        # Determine interpolation level.
        is_half_x = abs(abs(frac_x) - 0.5) < 1e-6
        is_half_y = abs(abs(frac_y) - 0.5) < 1e-6
        is_int_x = abs(frac_x) < 1e-6
        is_int_y = abs(frac_y) < 1e-6

        if is_int_x and is_int_y:
            # Integer-pel — direct copy.
            ix, iy = int(round(target_x)), int(round(target_y))
            return self._extract_clipped(ref, ix, iy, block_size)

        if (is_half_x or is_int_x) and (is_half_y or is_int_y):
            return self.half_pel_interpolation(ref, target_x, target_y, block_size)

        return self.quarter_pel_interpolation(ref, target_x, target_y, block_size)

    # ---- sub-pixel interpolation ----

    def half_pel_interpolation(
        self,
        frame: NDArray[np.float64],
        x: float,
        y: float,
        block_size: int,
    ) -> NDArray[np.float64]:
        """Half-pixel interpolation using the H.264 6-tap FIR filter.

        The filter kernel is ``[1, -5, 20, 20, -5, 1] / 32`` applied
        separably in the horizontal and vertical directions.

        Parameters
        ----------
        frame : ndarray
            Reference picture.
        x, y : float
            Sub-pixel position of the top-left corner of the block.
        block_size : int
            Side length.

        Returns
        -------
        ndarray
            Interpolated block, shape ``(block_size, block_size)``.
        """
        frame = frame.astype(np.float64)
        h, w = frame.shape[:2]
        taps = self._FIR_TAPS
        result = np.zeros((block_size, block_size), dtype=np.float64)

        ix = int(np.floor(x))
        iy = int(np.floor(y))
        frac_x = x - ix
        frac_y = y - iy

        is_half_x = abs(abs(frac_x) - 0.5) < 1e-6
        is_half_y = abs(abs(frac_y) - 0.5) < 1e-6

        def _clamp_px(frame: NDArray, py: int, px: int) -> float:
            py = max(0, min(py, h - 1))
            px = max(0, min(px, w - 1))
            return float(frame[py, px])

        if is_half_x and not is_half_y:
            # Horizontal half-pel only.
            for by_ in range(block_size):
                for bx_ in range(block_size):
                    py = iy + by_
                    px = ix + bx_
                    val = 0.0
                    for t in range(6):
                        val += taps[t] * _clamp_px(frame, py, px - 2 + t)
                    result[by_, bx_] = np.clip(np.round(val / self._FIR_NORM), 0, 255)

        elif is_half_y and not is_half_x:
            # Vertical half-pel only.
            for by_ in range(block_size):
                for bx_ in range(block_size):
                    py = iy + by_
                    px = ix + bx_
                    val = 0.0
                    for t in range(6):
                        val += taps[t] * _clamp_px(frame, py - 2 + t, px)
                    result[by_, bx_] = np.clip(np.round(val / self._FIR_NORM), 0, 255)

        else:
            # Both directions — horizontal first, then vertical on the
            # intermediate samples.
            pad = 3  # extra rows needed above and below
            intermediate_h = block_size + 5
            intermediate = np.zeros((intermediate_h, block_size), dtype=np.float64)
            for by_ in range(intermediate_h):
                for bx_ in range(block_size):
                    py = iy + by_ - 2
                    px = ix + bx_
                    val = 0.0
                    for t in range(6):
                        val += taps[t] * _clamp_px(frame, py, px - 2 + t)
                    intermediate[by_, bx_] = val / self._FIR_NORM

            for by_ in range(block_size):
                for bx_ in range(block_size):
                    val = 0.0
                    for t in range(6):
                        val += taps[t] * intermediate[by_ + t, bx_]
                    result[by_, bx_] = np.clip(np.round(val / self._FIR_NORM), 0, 255)

        return result

    def quarter_pel_interpolation(
        self,
        frame: NDArray[np.float64],
        x: float,
        y: float,
        block_size: int,
    ) -> NDArray[np.float64]:
        """Quarter-pixel interpolation via bilinear averaging of half-pel positions.

        The H.264 quarter-pel samples are defined as the average of the two
        nearest half-pel or integer-pel samples along the relevant axis.

        Parameters
        ----------
        frame, x, y, block_size :
            Same semantics as :meth:`half_pel_interpolation`.

        Returns
        -------
        ndarray
            Interpolated block, shape ``(block_size, block_size)``.
        """
        # Identify the two nearest half/integer positions and average.
        x0 = np.floor(x * 2) / 2.0  # round down to nearest half-pel
        y0 = np.floor(y * 2) / 2.0
        x1 = x0 + 0.5
        y1 = y0 + 0.5

        # Bilinear weights.
        wx = (x - x0) / 0.5  # 0..1 within the half-pel interval
        wy = (y - y0) / 0.5

        def _fetch(fx: float, fy: float) -> NDArray[np.float64]:
            frac_fx = fx - int(fx)
            frac_fy = fy - int(fy)
            if abs(frac_fx) < 1e-6 and abs(frac_fy) < 1e-6:
                return self._extract_clipped(frame, int(round(fx)), int(round(fy)), block_size)
            return self.half_pel_interpolation(frame, fx, fy, block_size)

        p00 = _fetch(x0, y0)
        p10 = _fetch(x1, y0)
        p01 = _fetch(x0, y1)
        p11 = _fetch(x1, y1)

        result = (
            (1 - wx) * (1 - wy) * p00
            + wx * (1 - wy) * p10
            + (1 - wx) * wy * p01
            + wx * wy * p11
        )
        return np.clip(np.round(result), 0, 255)

    # ---- utility ----

    @staticmethod
    def _extract_clipped(
        frame: NDArray[np.float64],
        x: int,
        y: int,
        block_size: int,
    ) -> NDArray[np.float64]:
        """Extract a block with boundary clamping (replication padding)."""
        h, w = frame.shape[:2]
        result = np.zeros((block_size, block_size), dtype=np.float64)
        for by_ in range(block_size):
            for bx_ in range(block_size):
                py = max(0, min(y + by_, h - 1))
                px = max(0, min(x + bx_, w - 1))
                result[by_, bx_] = frame[py, px]
        return result


# ---------------------------------------------------------------------------
# Bidirectional prediction
# ---------------------------------------------------------------------------

def bidirectional_predict(
    forward_ref: NDArray[np.float64],
    backward_ref: NDArray[np.float64],
    forward_mv: MotionVector,
    backward_mv: MotionVector,
    bx: int,
    by: int,
    block_size: int = 16,
) -> NDArray[np.float64]:
    """B-frame bidirectional prediction by averaging forward and backward compensated blocks.

    In B-frames the encoder has access to both a past and a future reference.
    The final prediction is the simple average of the two uni-directional
    predictions, which typically halves the prediction error variance.

    Parameters
    ----------
    forward_ref, backward_ref : ndarray
        The two reference pictures (2-D luma planes).
    forward_mv, backward_mv : MotionVector
        Motion vectors into each reference.
    bx, by : int
        Block position in the current frame.
    block_size : int
        Side length of the square block.

    Returns
    -------
    ndarray
        Averaged predicted block, shape ``(block_size, block_size)``.
    """
    mc = MotionCompensator()
    fwd = mc.compensate(forward_ref, forward_mv, bx, by, block_size)
    bwd = mc.compensate(backward_ref, backward_mv, bx, by, block_size)
    return np.clip(np.round((fwd + bwd) / 2.0), 0, 255)
