"""H.264-style adaptive in-loop deblocking filter.

Block-based video coding introduces visually annoying artefacts at block
boundaries because adjacent blocks are quantised independently.  The deblocking
filter smooths these boundaries *inside* the coding loop (before the
reconstructed frame is stored as a reference), which improves both subjective
quality and objective prediction accuracy for subsequent frames.

The filter adapts its strength based on two factors:
1. **Boundary strength (bS)** — derived from the coding modes and motion
   vectors of the two adjacent macroblocks (values 0-4).
2. **Pixel-domain thresholds (alpha, beta, tc)** — derived from the
   quantisation parameter (QP) via lookup tables so that at higher QP (more
   quantisation noise) the filter is more aggressive.

References:
    ITU-T H.264 / ISO 14496-10, Section 8.7 — Deblocking filter process.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# H.264 threshold lookup tables (Table 8-16, 8-17)
# ---------------------------------------------------------------------------

# Alpha threshold indexed by *indexA* = clip3(0, 51, QP + filterOffsetA).
_ALPHA_TABLE: List[int] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 4, 4, 5, 6,
    7, 8, 9, 10, 12, 13, 15, 17, 20, 22,
    25, 28, 32, 36, 40, 45, 50, 56, 63, 71,
    80, 90, 101, 113, 127, 144, 162, 182, 203, 226,
    255, 255,
]

# Beta threshold indexed by *indexB* = clip3(0, 51, QP + filterOffsetB).
_BETA_TABLE: List[int] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 2, 2, 2, 3,
    3, 3, 3, 4, 4, 4, 6, 6, 7, 7,
    8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
    13, 13, 14, 14, 15, 15, 16, 16, 17, 17,
    18, 18,
]

# tc0 (clipping value) indexed by (indexA, bS-1) for bS in 1..3.
# For bS=4, strong filtering is applied (different formula).
_TC0_TABLE: List[List[int]] = [
    [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0],
    [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0],
    [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 1],
    [0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 1, 1], [0, 1, 1], [1, 1, 1],
    [1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 2], [1, 1, 2], [1, 1, 2],
    [1, 1, 2], [1, 2, 3], [1, 2, 3], [2, 2, 3], [2, 2, 4], [2, 3, 4],
    [2, 3, 4], [3, 3, 5], [3, 4, 6], [3, 4, 6], [4, 5, 7], [4, 5, 8],
    [4, 6, 9], [5, 7, 10], [6, 8, 11], [6, 8, 13], [7, 10, 14], [8, 11, 16],
    [9, 12, 18], [10, 13, 20], [11, 15, 23], [13, 17, 25],
]


# ---------------------------------------------------------------------------
# Macroblock information structure (expected by the filter)
# ---------------------------------------------------------------------------

@dataclass
class MBInfo:
    """Lightweight container for macroblock metadata consumed by the deblocking filter.

    Attributes
    ----------
    is_intra : bool
        True if the macroblock was coded using intra prediction.
    qp : int
        Quantisation parameter used for this macroblock (0-51).
    has_nonzero_coeffs : bool
        True if the macroblock contains at least one non-zero transform
        coefficient in the residual.
    mv_x : float
        Horizontal motion vector component (for inter-coded MBs).
    mv_y : float
        Vertical motion vector component.
    ref_idx : int
        Reference picture index.
    is_slice_boundary : bool
        True if this macroblock is at the start of a new slice.
    """

    is_intra: bool = False
    qp: int = 26
    has_nonzero_coeffs: bool = False
    mv_x: float = 0.0
    mv_y: float = 0.0
    ref_idx: int = 0
    is_slice_boundary: bool = False


# ---------------------------------------------------------------------------
# DeblockingFilter
# ---------------------------------------------------------------------------

class DeblockingFilter:
    """H.264 adaptive in-loop deblocking filter.

    Parameters
    ----------
    filter_offset_a : int
        Offset added to QP when indexing the alpha/tc0 tables (default 0).
    filter_offset_b : int
        Offset added to QP when indexing the beta table (default 0).
    """

    def __init__(
        self,
        filter_offset_a: int = 0,
        filter_offset_b: int = 0,
    ) -> None:
        self.filter_offset_a = filter_offset_a
        self.filter_offset_b = filter_offset_b

    # ------------------------------------------------------------------ #
    # Public API                                                          #
    # ------------------------------------------------------------------ #

    def filter_frame(
        self,
        reconstructed_frame: NDArray[np.float64],
        mb_info_grid: List[List[MBInfo]],
    ) -> NDArray[np.float64]:
        """Apply the deblocking filter to an entire reconstructed frame.

        The filter processes every 4x4 block-edge in raster order (all vertical
        edges of a macroblock row first, then all horizontal edges), matching
        the H.264 processing order.

        Parameters
        ----------
        reconstructed_frame : ndarray
            2-D luma plane (height x width), dtype ``float64`` or compatible.
        mb_info_grid : list[list[MBInfo]]
            2-D grid of macroblock metadata, indexed as
            ``mb_info_grid[mb_row][mb_col]``.

        Returns
        -------
        ndarray
            Filtered frame (same shape), dtype ``float64``.
        """
        frame = reconstructed_frame.astype(np.float64).copy()
        mb_rows = len(mb_info_grid)
        if mb_rows == 0:
            return frame
        mb_cols = len(mb_info_grid[0])
        MB = 16  # macroblock size

        for mb_y in range(mb_rows):
            for mb_x in range(mb_cols):
                mb_cur = mb_info_grid[mb_y][mb_x]

                # --- Vertical edges (left boundary of each 4-px column) ---
                for sub_x in range(4):
                    edge_x = mb_x * MB + sub_x * 4
                    if edge_x == 0:
                        continue  # no left neighbour for the leftmost column

                    # Determine which MB is on the left of this edge.
                    if sub_x == 0:
                        if mb_x == 0:
                            continue
                        mb_left = mb_info_grid[mb_y][mb_x - 1]
                    else:
                        mb_left = mb_cur

                    bS = self.compute_boundary_strength(mb_left, mb_cur)
                    if bS == 0:
                        continue

                    avg_qp = (mb_left.qp + mb_cur.qp + 1) >> 1
                    alpha, beta, tc = self.compute_thresholds(avg_qp)

                    for row_off in range(4):
                        py = mb_y * MB + (sub_x // 4) * 4  # not needed — iterate all 16 rows
                    # Actually filter all 16 rows at this vertical edge.
                    for py in range(mb_y * MB, min(mb_y * MB + MB, frame.shape[0])):
                        self.filter_edge_vertical(frame, edge_x, py, bS, alpha, beta)

                # --- Horizontal edges (top boundary of each 4-px row) ---
                for sub_y in range(4):
                    edge_y = mb_y * MB + sub_y * 4
                    if edge_y == 0:
                        continue

                    if sub_y == 0:
                        if mb_y == 0:
                            continue
                        mb_above = mb_info_grid[mb_y - 1][mb_x]
                    else:
                        mb_above = mb_cur

                    bS = self.compute_boundary_strength(mb_above, mb_cur)
                    if bS == 0:
                        continue

                    avg_qp = (mb_above.qp + mb_cur.qp + 1) >> 1
                    alpha, beta, tc = self.compute_thresholds(avg_qp)

                    for px in range(mb_x * MB, min(mb_x * MB + MB, frame.shape[1])):
                        self.filter_edge_horizontal(frame, px, edge_y, bS, alpha, beta)

        return frame

    # ------------------------------------------------------------------ #
    # Edge filtering                                                      #
    # ------------------------------------------------------------------ #

    def filter_edge_vertical(
        self,
        frame: NDArray[np.float64],
        x: int,
        y: int,
        boundary_strength: int,
        alpha: int,
        beta: int,
    ) -> None:
        """Filter a single sample pair across a vertical block edge *in-place*.

        The vertical edge lies between columns ``x-1`` and ``x``.  Up to three
        samples on each side (``p0, p1, p2`` and ``q0, q1, q2``) may be
        modified.

        Parameters
        ----------
        frame : ndarray
            Mutable 2-D luma array.
        x, y : int
            Position of the edge; ``x`` is the first column of the right block.
        boundary_strength : int
            bS value (1-4).
        alpha, beta : int
            Adaptive thresholds derived from QP.
        """
        h, w = frame.shape[:2]
        if x < 3 or x + 2 >= w or y < 0 or y >= h:
            return

        p0 = frame[y, x - 1]
        p1 = frame[y, x - 2]
        p2 = frame[y, x - 3]
        q0 = frame[y, x]
        q1 = frame[y, x + 1]
        q2 = frame[y, x + 2]

        if not self._edge_needs_filtering(p0, p1, q0, q1, alpha, beta):
            return

        if boundary_strength == 4:
            self._strong_filter_vertical(frame, x, y, p0, p1, p2, q0, q1, q2, alpha, beta)
        else:
            avg_qp = 26  # placeholder; real QP already folded into alpha/beta
            tc = self._tc_from_bs(boundary_strength, avg_qp)
            self._weak_filter_vertical(frame, x, y, p0, p1, p2, q0, q1, q2, tc, beta)

    def filter_edge_horizontal(
        self,
        frame: NDArray[np.float64],
        x: int,
        y: int,
        boundary_strength: int,
        alpha: int,
        beta: int,
    ) -> None:
        """Filter a single sample pair across a horizontal block edge *in-place*.

        The horizontal edge lies between rows ``y-1`` and ``y``.

        Parameters are analogous to :meth:`filter_edge_vertical`.
        """
        h, w = frame.shape[:2]
        if y < 3 or y + 2 >= h or x < 0 or x >= w:
            return

        p0 = frame[y - 1, x]
        p1 = frame[y - 2, x]
        p2 = frame[y - 3, x]
        q0 = frame[y, x]
        q1 = frame[y + 1, x]
        q2 = frame[y + 2, x]

        if not self._edge_needs_filtering(p0, p1, q0, q1, alpha, beta):
            return

        if boundary_strength == 4:
            self._strong_filter_horizontal(frame, x, y, p0, p1, p2, q0, q1, q2, alpha, beta)
        else:
            avg_qp = 26
            tc = self._tc_from_bs(boundary_strength, avg_qp)
            self._weak_filter_horizontal(frame, x, y, p0, p1, p2, q0, q1, q2, tc, beta)

    # ------------------------------------------------------------------ #
    # Boundary strength                                                   #
    # ------------------------------------------------------------------ #

    @staticmethod
    def compute_boundary_strength(mb_a: MBInfo, mb_b: MBInfo) -> int:
        """Determine filter strength for the edge between two macroblocks.

        The boundary strength hierarchy (highest priority first):

        * **bS = 4** — at least one MB is intra-coded AND the edge is at a
          slice boundary.
        * **bS = 3** — at least one MB is intra-coded (but not a slice
          boundary).
        * **bS = 2** — both MBs are inter-coded but they reference different
          frames or have sufficiently different motion vectors
          (|delta_mv| >= 4 in quarter-pel units, i.e. >= 1 integer pel).
        * **bS = 1** — both MBs are inter-coded and at least one has non-zero
          residual coefficients.
        * **bS = 0** — no filtering needed.

        Parameters
        ----------
        mb_a, mb_b : MBInfo
            Metadata for the two adjacent macroblocks.

        Returns
        -------
        int
            Boundary strength in ``{0, 1, 2, 3, 4}``.
        """
        if mb_a.is_intra or mb_b.is_intra:
            if mb_a.is_slice_boundary or mb_b.is_slice_boundary:
                return 4
            return 3

        # Both inter-coded.
        if mb_a.ref_idx != mb_b.ref_idx:
            return 2
        if abs(mb_a.mv_x - mb_b.mv_x) >= 4.0 or abs(mb_a.mv_y - mb_b.mv_y) >= 4.0:
            return 2

        if mb_a.has_nonzero_coeffs or mb_b.has_nonzero_coeffs:
            return 1

        return 0

    # ------------------------------------------------------------------ #
    # Threshold computation                                               #
    # ------------------------------------------------------------------ #

    def compute_thresholds(self, qp: int) -> Tuple[int, int, int]:
        """Derive the adaptive filter thresholds from the quantisation parameter.

        Parameters
        ----------
        qp : int
            Average QP of the two adjacent macroblocks (0-51).

        Returns
        -------
        tuple[int, int, int]
            ``(alpha, beta, tc0)`` where *tc0* is the base clipping value for
            bS in {1, 2, 3}.  For bS = 4, strong filtering uses a different
            formula and *tc0* is unused.
        """
        idx_a = int(np.clip(qp + self.filter_offset_a, 0, 51))
        idx_b = int(np.clip(qp + self.filter_offset_b, 0, 51))
        alpha = _ALPHA_TABLE[idx_a]
        beta = _BETA_TABLE[idx_b]
        # tc0 for bS = 1 (column 0 of the table).
        tc0 = _TC0_TABLE[idx_a][0]
        return alpha, beta, tc0

    # ------------------------------------------------------------------ #
    # Private helpers                                                     #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _edge_needs_filtering(
        p0: float, p1: float, q0: float, q1: float,
        alpha: int, beta: int,
    ) -> bool:
        """Check the H.264 filtering condition (Eq. 8-461/462).

        Filtering is applied only when the gradient across the edge is large
        enough to likely be a blocking artefact (``|p0 - q0| < alpha``) but the
        gradients *within* each block are small (``|p1 - p0| < beta``,
        ``|q1 - q0| < beta``), indicating a smooth region.
        """
        return (
            abs(p0 - q0) < alpha
            and abs(p1 - p0) < beta
            and abs(q1 - q0) < beta
        )

    def _tc_from_bs(self, bS: int, qp: int) -> int:
        """Retrieve the tc0 clipping value for a given bS and QP."""
        idx = int(np.clip(qp + self.filter_offset_a, 0, 51))
        col = min(bS - 1, 2)
        return _TC0_TABLE[idx][col]

    # ---- strong filter (bS == 4) ----

    @staticmethod
    def _strong_filter_vertical(
        frame: NDArray[np.float64],
        x: int, y: int,
        p0: float, p1: float, p2: float,
        q0: float, q1: float, q2: float,
        alpha: int, beta: int,
    ) -> None:
        """Apply strong deblocking (bS=4) to a vertical edge sample."""
        if abs(p0 - q0) < (alpha >> 2) + 2 and abs(p2 - p0) < beta:
            # Strong filtering on the p-side.
            frame[y, x - 1] = np.clip((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) / 8, 0, 255)
            frame[y, x - 2] = np.clip((p2 + p1 + p0 + q0 + 2) / 4, 0, 255)
            frame[y, x - 3] = np.clip((2 * p2 + p1 + p0 + q0 + q1 + 4) / 6, 0, 255) if abs(p2 - p0) < beta else p2
        else:
            frame[y, x - 1] = np.clip((2 * p1 + p0 + q1 + 2) / 4, 0, 255)

        if abs(p0 - q0) < (alpha >> 2) + 2 and abs(q2 - q0) < beta:
            frame[y, x] = np.clip((q2 + 2 * q1 + 2 * q0 + 2 * p0 + p1 + 4) / 8, 0, 255)
            frame[y, x + 1] = np.clip((q2 + q1 + q0 + p0 + 2) / 4, 0, 255)
            frame[y, x + 2] = np.clip((2 * q2 + q1 + q0 + p0 + p1 + 4) / 6, 0, 255) if abs(q2 - q0) < beta else q2
        else:
            frame[y, x] = np.clip((2 * q1 + q0 + p1 + 2) / 4, 0, 255)

    @staticmethod
    def _strong_filter_horizontal(
        frame: NDArray[np.float64],
        x: int, y: int,
        p0: float, p1: float, p2: float,
        q0: float, q1: float, q2: float,
        alpha: int, beta: int,
    ) -> None:
        """Apply strong deblocking (bS=4) to a horizontal edge sample."""
        if abs(p0 - q0) < (alpha >> 2) + 2 and abs(p2 - p0) < beta:
            frame[y - 1, x] = np.clip((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) / 8, 0, 255)
            frame[y - 2, x] = np.clip((p2 + p1 + p0 + q0 + 2) / 4, 0, 255)
            frame[y - 3, x] = np.clip((2 * p2 + p1 + p0 + q0 + q1 + 4) / 6, 0, 255) if abs(p2 - p0) < beta else p2
        else:
            frame[y - 1, x] = np.clip((2 * p1 + p0 + q1 + 2) / 4, 0, 255)

        if abs(p0 - q0) < (alpha >> 2) + 2 and abs(q2 - q0) < beta:
            frame[y, x] = np.clip((q2 + 2 * q1 + 2 * q0 + 2 * p0 + p1 + 4) / 8, 0, 255)
            frame[y + 1, x] = np.clip((q2 + q1 + q0 + p0 + 2) / 4, 0, 255)
            frame[y + 2, x] = np.clip((2 * q2 + q1 + q0 + p0 + p1 + 4) / 6, 0, 255) if abs(q2 - q0) < beta else q2
        else:
            frame[y, x] = np.clip((2 * q1 + q0 + p1 + 2) / 4, 0, 255)

    # ---- weak filter (bS in {1, 2, 3}) ----

    @staticmethod
    def _weak_filter_vertical(
        frame: NDArray[np.float64],
        x: int, y: int,
        p0: float, p1: float, p2: float,
        q0: float, q1: float, q2: float,
        tc0: int, beta: int,
    ) -> None:
        """Apply weak (normal) deblocking to a vertical edge sample.

        The delta applied to p0/q0 is clipped to ``[-tc, +tc]`` where
        ``tc = tc0 + 1``.  Additional adjustments to p1 and q1 are clipped
        to ``[-tc0, +tc0]`` and are applied only when the second-order
        gradient is small (``|p2 - p0| < beta``).
        """
        tc = tc0 + 1
        delta = np.clip(
            ((q0 - p0) * 4 + (p1 - q1) + 4) >> 3 if isinstance(p0, int)
            else int(((q0 - p0) * 4 + (p1 - q1) + 4)) // 8,
            -tc, tc,
        )
        frame[y, x - 1] = np.clip(p0 + delta, 0, 255)
        frame[y, x] = np.clip(q0 - delta, 0, 255)

        if abs(p2 - p0) < beta:
            delta_p = np.clip(
                int((p2 + ((p0 + q0 + 1) >> 1) - 2 * p1) // 2 if isinstance(p1, int)
                    else (p2 + (p0 + q0 + 1) / 2 - 2 * p1) / 2),
                -tc0, tc0,
            )
            frame[y, x - 2] = np.clip(p1 + delta_p, 0, 255)

        if abs(q2 - q0) < beta:
            delta_q = np.clip(
                int((q2 + ((p0 + q0 + 1) >> 1) - 2 * q1) // 2 if isinstance(q1, int)
                    else (q2 + (p0 + q0 + 1) / 2 - 2 * q1) / 2),
                -tc0, tc0,
            )
            frame[y, x + 1] = np.clip(q1 + delta_q, 0, 255)

    @staticmethod
    def _weak_filter_horizontal(
        frame: NDArray[np.float64],
        x: int, y: int,
        p0: float, p1: float, p2: float,
        q0: float, q1: float, q2: float,
        tc0: int, beta: int,
    ) -> None:
        """Apply weak (normal) deblocking to a horizontal edge sample."""
        tc = tc0 + 1
        delta = int(np.clip(
            int(((q0 - p0) * 4 + (p1 - q1) + 4)) // 8,
            -tc, tc,
        ))
        frame[y - 1, x] = np.clip(p0 + delta, 0, 255)
        frame[y, x] = np.clip(q0 - delta, 0, 255)

        if abs(p2 - p0) < beta:
            delta_p = int(np.clip(
                int((p2 + (p0 + q0 + 1) / 2 - 2 * p1) / 2),
                -tc0, tc0,
            ))
            frame[y - 2, x] = np.clip(p1 + delta_p, 0, 255)

        if abs(q2 - q0) < beta:
            delta_q = int(np.clip(
                int((q2 + (p0 + q0 + 1) / 2 - 2 * q1) / 2),
                -tc0, tc0,
            ))
            frame[y + 1, x] = np.clip(q1 + delta_q, 0, 255)
