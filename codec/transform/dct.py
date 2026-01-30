"""Discrete Cosine Transform (DCT) implementations for video coding.

This module provides several transform variants used in H.264/AVC-style
video compression:

1. **Type-II 2-D DCT / Type-III inverse** — the "textbook" floating-point
   DCT computed from first principles using cosine basis functions.
2. **H.264 integer 4x4 transform** — the butterfly-based integer
   approximation to the 4x4 DCT adopted by H.264/AVC to eliminate
   encoder/decoder mismatch caused by floating-point rounding.
3. **4x4 Hadamard transform** — used in H.264 for the DC coefficients of
   the luma 4x4 blocks within a 16x16 intra-predicted macroblock, and for
   the 2x2 chroma DC block.

Mathematical background
-----------------------
The 1-D Type-II DCT of an *N*-point sequence *x[n]* is defined as:

.. math::

    X[k] = \\alpha(k) \\sum_{n=0}^{N-1} x[n]
            \\cos\\!\\left(\\frac{\\pi (2n+1) k}{2N}\\right),
            \\quad k = 0, 1, \\ldots, N-1

where the normalisation factor is:

.. math::

    \\alpha(k) = \\begin{cases}
        \\sqrt{1/N}   & k = 0 \\\\
        \\sqrt{2/N}   & k > 0
    \\end{cases}

The 2-D DCT of an *N x N* block is separable and equals the 1-D DCT
applied first along the rows, then along the columns (or vice-versa).

The inverse (Type-III) DCT is the transpose of the forward transform under
the orthonormal basis, and is applied to reconstruct spatial-domain samples
from frequency-domain coefficients.

H.264 integer transform
-----------------------
Instead of the floating-point DCT, H.264 specifies a 4x4 integer core
transform matrix::

    Cf = [[ 1,  1,  1,  1],
          [ 2,  1, -1, -2],
          [ 1, -1, -1,  1],
          [ 1, -2,  2, -1]]

The forward transform is ``Y = Cf @ X @ Cf^T``, followed by element-wise
post-scaling that is folded into the quantisation step.  The inverse is
``X' = Ci^T @ Y @ Ci`` with ``Ci`` being the inverse core matrix.  Because
all arithmetic is integer, the transform is exactly invertible and there is
no mismatch between different implementations.
"""

from __future__ import annotations

import numpy as np


# ======================================================================
# Floating-point DCT-II / DCT-III (any block size)
# ======================================================================

def _dct_1d_matrix(n: int) -> np.ndarray:
    """Build the *N x N* orthonormal DCT-II basis matrix.

    Entry ``(k, i)`` of the matrix is:

    .. math::

        C_{k,i} = \\alpha(k) \\cos\\!\\left(\\frac{\\pi (2i+1) k}{2N}\\right)

    Parameters
    ----------
    n : int
        Block size (e.g. 4 or 8).

    Returns
    -------
    np.ndarray
        Shape ``(n, n)``, dtype ``float64``.
    """
    mat = np.zeros((n, n), dtype=np.float64)
    for k in range(n):
        alpha = np.sqrt(1.0 / n) if k == 0 else np.sqrt(2.0 / n)
        for i in range(n):
            mat[k, i] = alpha * np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    return mat


def dct_2d(block: np.ndarray) -> np.ndarray:
    """Compute the 2-D Type-II DCT of a square block.

    Uses the separable property: ``Y = C @ x @ C^T`` where *C* is the 1-D
    orthonormal DCT-II matrix.

    Parameters
    ----------
    block : np.ndarray
        2-D array of shape ``(N, N)`` with pixel values (any numeric dtype).

    Returns
    -------
    np.ndarray
        2-D ``float64`` array of DCT coefficients, same shape as *block*.

    Raises
    ------
    ValueError
        If *block* is not square or not 2-D.
    """
    if block.ndim != 2:
        raise ValueError(f"Expected 2-D array, got {block.ndim}-D")
    if block.shape[0] != block.shape[1]:
        raise ValueError(f"Block must be square, got shape {block.shape}")

    n = block.shape[0]
    c = _dct_1d_matrix(n)
    return c @ block.astype(np.float64) @ c.T


def idct_2d(coefficients: np.ndarray) -> np.ndarray:
    """Compute the 2-D inverse DCT (Type-III) of a coefficient block.

    Because the DCT-II basis matrix *C* is orthonormal, the inverse is
    simply ``x = C^T @ Y @ C``.

    Parameters
    ----------
    coefficients : np.ndarray
        2-D ``(N, N)`` array of DCT coefficients.

    Returns
    -------
    np.ndarray
        Reconstructed spatial-domain block (``float64``).

    Raises
    ------
    ValueError
        If *coefficients* is not a square 2-D array.
    """
    if coefficients.ndim != 2:
        raise ValueError(f"Expected 2-D array, got {coefficients.ndim}-D")
    if coefficients.shape[0] != coefficients.shape[1]:
        raise ValueError(f"Block must be square, got shape {coefficients.shape}")

    n = coefficients.shape[0]
    c = _dct_1d_matrix(n)
    return c.T @ coefficients.astype(np.float64) @ c


# ======================================================================
# H.264-style integer 4x4 transform
# ======================================================================

# Core forward transform matrix (Cf) from ITU-T H.264 / ISO 14496-10.
_CF = np.array(
    [
        [1,  1,  1,  1],
        [2,  1, -1, -2],
        [1, -1, -1,  1],
        [1, -2,  2, -1],
    ],
    dtype=np.int32,
)

# Core inverse transform matrix (Ci).
# Ci = Cf^{-T} (up to scaling), given explicitly by the spec.
_CI = np.array(
    [
        [1,  1,   1,  1],
        [1,  1/2, -1/2, -1],
        [1, -1,  -1,  1],
        [1/2, -1,  1, -1/2],
    ],
    dtype=np.float64,
)

# For the purely integer path we use the exact integer matrices.
_CI_INT = np.array(
    [
        [1,  1,  1,  1],
        [1,  1, -1, -1],
        [1, -1, -1,  1],
        [1, -1,  1, -1],
    ],
    dtype=np.int32,
)

# Element-wise post-scaling factor matrix Ef for the forward transform.
# In the spec the scaling is folded into quantisation; here we store it
# separately so that the transform itself produces "unscaled" coefficients
# that are compatible with the quantisation tables.
_EF = np.array(
    [
        [1/4,   1/(2*np.sqrt(10)),  1/4,   1/(2*np.sqrt(10))],
        [1/(2*np.sqrt(10)), 1/10,   1/(2*np.sqrt(10)), 1/10],
        [1/4,   1/(2*np.sqrt(10)),  1/4,   1/(2*np.sqrt(10))],
        [1/(2*np.sqrt(10)), 1/10,   1/(2*np.sqrt(10)), 1/10],
    ],
    dtype=np.float64,
)


def integer_dct_4x4(block: np.ndarray) -> np.ndarray:
    """H.264-style 4x4 integer forward transform.

    Computes ``Y = Cf @ X @ Cf^T`` where *Cf* is the H.264 core transform
    matrix::

        Cf = [[ 1,  1,  1,  1],
              [ 2,  1, -1, -2],
              [ 1, -1, -1,  1],
              [ 1, -2,  2, -1]]

    The result contains integer coefficients that have *not* yet been
    post-scaled; the post-scaling is folded into the quantisation step
    (see :mod:`codec.transform.quantization`).

    Parameters
    ----------
    block : np.ndarray
        4x4 integer or float block of spatial-domain samples.

    Returns
    -------
    np.ndarray
        4x4 ``int32`` array of unscaled transform coefficients.

    Raises
    ------
    ValueError
        If *block* is not 4x4.
    """
    if block.shape != (4, 4):
        raise ValueError(f"Expected 4x4 block, got {block.shape}")
    x = block.astype(np.int32)
    return _CF @ x @ _CF.T


def integer_idct_4x4(coefficients: np.ndarray) -> np.ndarray:
    """H.264-style 4x4 integer inverse transform.

    Computes the inverse of :func:`integer_dct_4x4`.  In the standard the
    inverse core matrix is::

        Ci^T @ Y @ Ci

    with appropriate rounding.  The result is an integer approximation of
    the original spatial-domain block (before quantisation losses).

    Parameters
    ----------
    coefficients : np.ndarray
        4x4 array of (dequantised) transform coefficients.

    Returns
    -------
    np.ndarray
        4x4 ``int32`` reconstructed block.

    Raises
    ------
    ValueError
        If *coefficients* is not 4x4.
    """
    if coefficients.shape != (4, 4):
        raise ValueError(f"Expected 4x4 coefficients, got {coefficients.shape}")

    y = coefficients.astype(np.float64)
    # Apply the inverse core transform: X = Ci^T @ Y @ Ci
    result = _CI.T @ y @ _CI
    # Round and convert to integer
    return np.round(result).astype(np.int32)


# ======================================================================
# 4x4 Hadamard transform
# ======================================================================

_H4 = np.array(
    [
        [1,  1,  1,  1],
        [1,  1, -1, -1],
        [1, -1, -1,  1],
        [1, -1,  1, -1],
    ],
    dtype=np.int32,
)


def hadamard_4x4(block: np.ndarray) -> np.ndarray:
    """4x4 Hadamard transform.

    In H.264 the Hadamard transform is applied to the DC coefficients of
    sixteen 4x4 luma blocks within a 16x16 intra-predicted macroblock.  It
    decorrelates the DC coefficients similarly to a 2-D DCT, but uses only
    additions and subtractions.

    The transform is ``Y = H @ X @ H^T`` where *H* is::

        H = [[ 1,  1,  1,  1],
             [ 1,  1, -1, -1],
             [ 1, -1, -1,  1],
             [ 1, -1,  1, -1]]

    A normalisation factor of ``1/2`` is applied to keep the dynamic range
    manageable (the Hadamard matrix has an inherent gain of 4 when applied
    in 2-D).

    Parameters
    ----------
    block : np.ndarray
        4x4 array of DC coefficients (integer or float).

    Returns
    -------
    np.ndarray
        4x4 ``int32`` array of transformed coefficients.

    Raises
    ------
    ValueError
        If *block* is not 4x4.
    """
    if block.shape != (4, 4):
        raise ValueError(f"Expected 4x4 block, got {block.shape}")
    x = block.astype(np.int32)
    result = _H4 @ x @ _H4.T
    # Normalise by dividing by 2 (bitwise shift for speed)
    return (result + (result >= 0).astype(np.int32)) >> 1


def inverse_hadamard_4x4(coefficients: np.ndarray) -> np.ndarray:
    """Inverse 4x4 Hadamard transform.

    Recovers the original DC coefficients from the Hadamard-domain
    representation.  Because the Hadamard matrix is its own inverse (up to
    a scale factor), the inverse transform is identical in structure to the
    forward transform, differing only in normalisation.

    Parameters
    ----------
    coefficients : np.ndarray
        4x4 array of Hadamard-domain coefficients.

    Returns
    -------
    np.ndarray
        4x4 ``int32`` array of reconstructed DC coefficients.

    Raises
    ------
    ValueError
        If *coefficients* is not 4x4.
    """
    if coefficients.shape != (4, 4):
        raise ValueError(f"Expected 4x4 coefficients, got {coefficients.shape}")
    y = coefficients.astype(np.int32)
    result = _H4 @ y @ _H4.T
    # The forward transform divided by 2, so here we also divide by 2
    # to get back to the original scale: total gain = H*H/4 = 4*I
    # (each dimension contributes sqrt(4)=2, so 2D gain is 4).
    return (result + (result >= 0).astype(np.int32)) >> 1
