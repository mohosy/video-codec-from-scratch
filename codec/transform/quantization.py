"""H.264-style quantization and scanning for transform coefficients.

This module implements the quantization layer that sits between the transform
(DCT / integer transform) and the entropy coder.  It converts floating-point
or large-dynamic-range integer coefficients into small quantization *levels*
that can be efficiently entropy-coded.

H.264 quantization overview
----------------------------
H.264/AVC controls quantization through a **Quantization Parameter** (QP)
ranging from 0 (finest, highest quality) to 51 (coarsest, lowest quality).
The QP increases in steps of 6 that each double the quantization step size,
giving a roughly logarithmic relationship between QP and distortion.

The forward quantization of a transform coefficient ``W[i][j]`` is:

.. math::

    Z[i][j] = \\operatorname{sign}(W[i][j])
              \\left\\lfloor
                  \\frac{|W[i][j]| \\cdot MF[i][j] + f}{2^{qbits}}
              \\right\\rfloor

where:

* ``MF`` is a position-dependent *multiplication factor* derived from the
  scaling matrix and the QP.
* ``qbits = 15 + floor(QP / 6)``
* ``f`` is the *dead-zone* offset, typically ``(1/3) * 2^qbits`` for
  inter blocks and ``(1/6) * 2^qbits`` for intra blocks.

The inverse (dequantization) is:

.. math::

    W'[i][j] = Z[i][j] \\cdot V[i][j] \\cdot 2^{\\lfloor QP/6 \\rfloor}

where ``V`` is the inverse scaling matrix.

Zig-zag scan
-------------
After quantization the 2-D block of levels is serialized into a 1-D array
using a zig-zag scan order.  This groups low-frequency coefficients (which
tend to be large) at the beginning and high-frequency coefficients (which
tend to be zero after quantization) at the end, facilitating run-length and
variable-length coding in the entropy coder.
"""

from __future__ import annotations

from typing import Literal

import numpy as np


# ======================================================================
# Zig-zag scan tables
# ======================================================================

#: 4x4 zig-zag scan order (row, col) — the same order used in H.264.
ZIGZAG_4X4: list[tuple[int, int]] = [
    (0, 0), (0, 1), (1, 0), (2, 0),
    (1, 1), (0, 2), (0, 3), (1, 2),
    (2, 1), (3, 0), (3, 1), (2, 2),
    (1, 3), (2, 3), (3, 2), (3, 3),
]

#: 8x8 zig-zag scan order.
ZIGZAG_8X8: list[tuple[int, int]] = []
# Build programmatically using the standard diagonal traversal.
_n8 = 8
for _s in range(2 * _n8 - 1):
    if _s % 2 == 0:
        # Even diagonals: go downward (increasing row)
        _r_start = min(_s, _n8 - 1)
        _c_start = _s - _r_start
        while _r_start >= 0 and _c_start < _n8:
            ZIGZAG_8X8.append((_r_start, _c_start))
            _r_start -= 1
            _c_start += 1
    else:
        # Odd diagonals: go upward (increasing col in the inner loop)
        _c_start_val = min(_s, _n8 - 1)
        _r_start_val = _s - _c_start_val
        while _c_start_val >= 0 and _r_start_val < _n8:
            ZIGZAG_8X8.append((_r_start_val, _c_start_val))
            _r_start_val += 1
            _c_start_val -= 1


def zigzag_scan(block: np.ndarray) -> np.ndarray:
    """Serialize a 2-D coefficient block into a 1-D array via zig-zag scan.

    Parameters
    ----------
    block : np.ndarray
        Square 2-D array of size 4x4 or 8x8.

    Returns
    -------
    np.ndarray
        1-D array of length ``N*N`` in zig-zag order.

    Raises
    ------
    ValueError
        If the block size is not 4 or 8.
    """
    if block.ndim != 2 or block.shape[0] != block.shape[1]:
        raise ValueError(f"Expected square 2-D block, got shape {block.shape}")
    n = block.shape[0]
    if n == 4:
        order = ZIGZAG_4X4
    elif n == 8:
        order = ZIGZAG_8X8
    else:
        raise ValueError(f"Zig-zag scan supports sizes 4 and 8, got {n}")
    return np.array([block[r, c] for r, c in order], dtype=block.dtype)


def inverse_zigzag(array: np.ndarray, size: int) -> np.ndarray:
    """Reconstruct a 2-D block from a zig-zag-scanned 1-D array.

    Parameters
    ----------
    array : np.ndarray
        1-D array of length ``size * size``.
    size : int
        Side length of the output block (4 or 8).

    Returns
    -------
    np.ndarray
        2-D array of shape ``(size, size)``.
    """
    if array.ndim != 1:
        raise ValueError("Expected 1-D array")
    if size == 4:
        order = ZIGZAG_4X4
    elif size == 8:
        order = ZIGZAG_8X8
    else:
        raise ValueError(f"Inverse zig-zag supports sizes 4 and 8, got {size}")
    if len(array) != size * size:
        raise ValueError(f"Array length {len(array)} != {size}*{size}")
    block = np.zeros((size, size), dtype=array.dtype)
    for idx, (r, c) in enumerate(order):
        block[r, c] = array[idx]
    return block


# ======================================================================
# H.264 quantization tables
# ======================================================================

class QuantizationMatrix:
    """H.264 scaling / multiplication-factor matrices for 4x4 transforms.

    In the H.264 specification the quantization and dequantization use
    position-dependent factors stored in small lookup tables that cycle with
    a period of 6 in QP.  This class precomputes those tables.

    The three distinct scale factors that appear in the 4x4 matrix positions
    are conventionally labelled *a*, *b*, *c* (corresponding to the three
    unique values of ``PF[i][j]`` in the spec).

    Attributes
    ----------
    MF : np.ndarray
        Forward multiplication factors, shape ``(6, 4, 4)`` — indexed by
        ``QP % 6``.
    V : np.ndarray
        Inverse (dequantization) scaling factors, shape ``(6, 4, 4)``.
    """

    # The three position-factor indices for each cell of a 4x4 block.
    # 0 -> 'a' position, 1 -> 'b' position, 2 -> 'c' position.
    _POS_TYPE: np.ndarray = np.array(
        [
            [0, 2, 0, 2],
            [2, 1, 2, 1],
            [0, 2, 0, 2],
            [2, 1, 2, 1],
        ],
        dtype=np.int32,
    )

    # Forward MF values for QP%6 = 0..5, indexed by position type (a, b, c).
    # These are taken from Table 8-15 of the H.264 spec.
    _MF_TABLE: list[list[int]] = [
        # [a,     b,     c   ]
        [13107, 5243,  8066],   # QP%6 == 0
        [11916, 4660,  7490],   # QP%6 == 1
        [10082, 4194,  6554],   # QP%6 == 2
        [9362,  3647,  5825],   # QP%6 == 3
        [8192,  3355,  5243],   # QP%6 == 4
        [7282,  2893,  4559],   # QP%6 == 5
    ]

    # Inverse V values for QP%6 = 0..5, indexed by position type.
    _V_TABLE: list[list[int]] = [
        [10, 16, 13],   # QP%6 == 0
        [11, 18, 14],   # QP%6 == 1
        [13, 20, 16],   # QP%6 == 2
        [14, 23, 18],   # QP%6 == 3
        [16, 25, 20],   # QP%6 == 4
        [18, 29, 23],   # QP%6 == 5
    ]

    def __init__(self) -> None:
        self.MF: np.ndarray = np.zeros((6, 4, 4), dtype=np.int64)
        self.V: np.ndarray = np.zeros((6, 4, 4), dtype=np.int64)
        for qp_mod in range(6):
            for i in range(4):
                for j in range(4):
                    pt = int(self._POS_TYPE[i, j])
                    self.MF[qp_mod, i, j] = self._MF_TABLE[qp_mod][pt]
                    self.V[qp_mod, i, j] = self._V_TABLE[qp_mod][pt]


# Module-level singleton so tables are built only once.
_QM = QuantizationMatrix()


# ======================================================================
# Forward and inverse quantization
# ======================================================================

def quantize_block(
    coefficients: np.ndarray,
    qp: int,
    block_type: Literal["luma", "chroma", "luma_dc", "chroma_dc"] = "luma",
) -> np.ndarray:
    """Forward quantization of a 4x4 coefficient block.

    Implements the H.264 quantization formula:

    .. math::

        \\text{level}[i][j] = \\operatorname{sign}(W)
            \\left\\lfloor
                \\frac{|W| \\cdot MF[i][j] + f}{2^{qbits}}
            \\right\\rfloor

    where ``qbits = 15 + floor(QP / 6)`` and *f* is a dead-zone offset
    that depends on the block type:

    * Intra (``'luma'``, ``'luma_dc'``): ``f = (2^qbits) / 3``
    * Inter (``'chroma'``, ``'chroma_dc'``): ``f = (2^qbits) / 6``

    The dead zone pushes small coefficients to zero more aggressively for
    inter blocks, improving rate-distortion performance because inter
    residuals tend to be sparser.

    Parameters
    ----------
    coefficients : np.ndarray
        4x4 array of integer transform coefficients (output of the integer
        DCT).
    qp : int
        Quantization parameter in the range 0–51.
    block_type : str
        One of ``'luma'``, ``'chroma'``, ``'luma_dc'``, ``'chroma_dc'``.

    Returns
    -------
    np.ndarray
        4x4 ``int32`` array of quantization levels.

    Raises
    ------
    ValueError
        If *qp* is out of range or *coefficients* is not 4x4.
    """
    if coefficients.shape != (4, 4):
        raise ValueError(f"Expected 4x4 block, got {coefficients.shape}")
    if not 0 <= qp <= 51:
        raise ValueError(f"QP must be in [0, 51], got {qp}")

    qp_mod = qp % 6
    qp_div = qp // 6
    qbits = 15 + qp_div

    mf = _QM.MF[qp_mod]  # (4, 4)

    # Dead-zone offset
    if block_type in ("luma", "luma_dc"):
        f = (1 << qbits) // 3
    else:
        f = (1 << qbits) // 6

    w = coefficients.astype(np.int64)
    sign = np.sign(w)
    abs_w = np.abs(w)

    levels = sign * ((abs_w * mf + f) >> qbits)
    return levels.astype(np.int32)


def dequantize_block(
    levels: np.ndarray,
    qp: int,
    block_type: Literal["luma", "chroma", "luma_dc", "chroma_dc"] = "luma",
) -> np.ndarray:
    """Inverse quantization (rescaling) of a 4x4 level block.

    Reconstructs approximate transform coefficients from quantized levels:

    .. math::

        W'[i][j] = Z[i][j] \\cdot V[i][j] \\cdot 2^{\\lfloor QP/6 \\rfloor}

    Parameters
    ----------
    levels : np.ndarray
        4x4 ``int32`` array of quantization levels.
    qp : int
        Quantization parameter (0–51).
    block_type : str
        Block type label (currently unused but reserved for future scaling-
        list selection).

    Returns
    -------
    np.ndarray
        4x4 ``int32`` array of rescaled (dequantized) coefficients.
    """
    if levels.shape != (4, 4):
        raise ValueError(f"Expected 4x4 block, got {levels.shape}")
    if not 0 <= qp <= 51:
        raise ValueError(f"QP must be in [0, 51], got {qp}")

    qp_mod = qp % 6
    qp_div = qp // 6

    v = _QM.V[qp_mod]  # (4, 4)
    z = levels.astype(np.int64)

    coefficients = z * v * (1 << qp_div)
    return coefficients.astype(np.int32)


# ======================================================================
# Adaptive quantization
# ======================================================================

def adaptive_quantization(
    block: np.ndarray,
    base_qp: int,
    variance: float,
) -> int:
    """Compute an adapted QP for a block based on spatial variance.

    Human vision is less sensitive to quantization artifacts in regions with
    high spatial detail (texture) than in smooth / flat regions.  Adaptive
    quantization exploits this by *lowering* QP (finer quantization) in
    textured areas and *raising* it in flat areas relative to a base QP.

    The adaptation formula is:

    .. math::

        QP_{\\text{adapted}} = \\text{base\\_qp}
            + \\text{round}\\!\\left(
                k \\cdot \\ln\\!\\left(
                    \\frac{\\sigma_{\\text{ref}}^2}{\\max(\\text{variance}, \\epsilon)}
                \\right)
            \\right)

    where ``k`` is a sensitivity constant and ``sigma_ref`` is a reference
    variance.  When the block variance is *below* the reference, the log
    term is positive and QP increases (coarser); when *above*, QP decreases
    (finer).

    Parameters
    ----------
    block : np.ndarray
        The spatial-domain block (used only for its shape — the caller
        pre-computes the variance).
    base_qp : int
        The slice-level (default) QP before adaptation.
    variance : float
        Spatial variance of the block (e.g. ``np.var(block)``).

    Returns
    -------
    int
        Adapted QP, clamped to [0, 51].
    """
    sigma_ref_sq: float = 500.0      # Reference variance (tunable)
    k: float = 2.0                   # Sensitivity (tunable)
    epsilon: float = 1.0             # Avoid log(0)

    log_ratio = np.log(sigma_ref_sq / max(variance, epsilon))
    delta_qp = int(round(k * log_ratio))
    adapted = base_qp + delta_qp
    return int(np.clip(adapted, 0, 51))
