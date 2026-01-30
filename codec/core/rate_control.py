"""Rate control module for the video encoder.

Implements frame-level and macroblock-level QP adjustment based on a
simplified R-lambda model.  The controller allocates a bit budget per GOP,
distributes bits across frame types (I, P, B), and adjusts the quantization
parameter to meet a target bitrate while maintaining stable visual quality.

R-lambda model
--------------
The relationship between rate *R*, distortion *D*, and the Lagrangian
multiplier *lambda* is modelled as:

.. math::

    R = a \\cdot \\lambda^{-b}

where *a* and *b* are content-dependent parameters estimated online.  The
QP is derived from *lambda* via:

.. math::

    QP = 4.2005 \\cdot \\ln(\\lambda) + 13.7122

This mapping is taken from the HM reference encoder's empirical fit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from codec.core.frame import FrameType


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class RateControlConfig:
    """Parameters for the rate controller.

    Attributes:
        target_bitrate: Target bitrate in bits per second.
        fps: Frame rate of the video sequence.
        gop_size: Number of frames per Group of Pictures.
        initial_qp: Starting QP before any adaptation.
        min_qp: Minimum allowed QP (best quality).
        max_qp: Maximum allowed QP (worst quality).
    """

    target_bitrate: float = 1_000_000.0
    fps: float = 30.0
    gop_size: int = 12
    initial_qp: int = 28
    min_qp: int = 10
    max_qp: int = 51


# ---------------------------------------------------------------------------
# Rate Controller
# ---------------------------------------------------------------------------

class RateController:
    """Frame-level and MB-level rate control using an R-lambda model.

    The controller maintains a virtual buffer whose fullness drives QP
    adjustments.  I-frames receive a larger share of the bit budget than
    P- and B-frames.

    Args:
        target_bitrate: Target bitrate in bits per second.
        fps: Video frame rate.
        gop_size: Frames per GOP.
    """

    # Bit allocation weights per frame type (relative).
    _WEIGHT_I: float = 4.0
    _WEIGHT_P: float = 1.0
    _WEIGHT_B: float = 0.5

    def __init__(
        self,
        target_bitrate: float,
        fps: float,
        gop_size: int,
        initial_qp: int = 28,
    ) -> None:
        self._target_bitrate = target_bitrate
        self._fps = fps
        self._gop_size = gop_size
        self._initial_qp = initial_qp

        # Bits per frame at the target rate.
        self._bits_per_frame: float = target_bitrate / fps

        # Virtual buffer model.
        self._buffer_bits: float = 0.0
        self._buffer_size: float = target_bitrate  # 1 second buffer
        self._target_fullness: float = 0.5  # aim for 50% full

        # GOP-level budget tracking.
        self._gop_bits_remaining: float = self._bits_per_frame * gop_size
        self._gop_frames_remaining: int = gop_size

        # Running statistics for the R-lambda model.
        self._alpha: float = 6.7542
        self._beta: float = 1.7860

        # History for online model update.
        self._frame_count: int = 0
        self._total_bits: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_frame_qp(self, frame_type: FrameType, buffer_fullness: Optional[float] = None) -> int:
        """Compute the QP for the next frame based on type and buffer state.

        Args:
            frame_type: The coding type of the upcoming frame.
            buffer_fullness: Override for virtual buffer fullness (0..1).
                If ``None``, the internal buffer model is used.

        Returns:
            Quantization parameter in [10, 51].
        """
        if buffer_fullness is None:
            buffer_fullness = self._buffer_bits / self._buffer_size if self._buffer_size > 0 else 0.5

        # Target bits for this frame.
        target_bits = self._allocate_frame_bits(frame_type)

        # Compute lambda from target bits using the R-lambda model.
        if target_bits > 0:
            lam = self._alpha * (self._bits_per_frame / target_bits) ** self._beta
        else:
            lam = 1.0

        # Clamp lambda to reasonable range.
        lam = max(0.1, min(lam, 10000.0))

        # Convert lambda to QP.
        qp = self._lambda_to_qp(lam)

        # Buffer-based QP adjustment: push QP up if buffer is too full,
        # down if it's too empty.
        deviation = buffer_fullness - self._target_fullness
        qp_adjust = int(round(deviation * 12.0))
        qp += qp_adjust

        # Frame-type offsets (B-frames get higher QP, I-frames get lower).
        if frame_type == FrameType.I_FRAME:
            qp -= 2
        elif frame_type == FrameType.B_FRAME:
            qp += 2

        return max(10, min(51, qp))

    def get_mb_qp(self, base_qp: int, mb_complexity: float, bits_remaining: float) -> int:
        """Adjust QP at the macroblock level based on local complexity.

        Higher-complexity macroblocks may need more bits (lower QP) or, if
        the budget is tight, fewer bits (higher QP).

        Args:
            base_qp: The frame-level QP.
            mb_complexity: Scalar measure of macroblock complexity (e.g.
                variance of the prediction residual, normalised to [0, 1]).
            bits_remaining: Fraction of the frame bit budget still available.

        Returns:
            Adjusted QP in [10, 51].
        """
        # If lots of budget left and high complexity, allow lower QP.
        # If budget tight and high complexity, raise QP.
        budget_factor = bits_remaining - 0.5  # [-0.5, +0.5]
        complexity_offset = (mb_complexity - 0.5) * 4.0  # [-2, +2]

        # When budget is plentiful, give complex MBs more bits (lower QP).
        # When budget is scarce, raise QP for complex MBs.
        adjust = -budget_factor * complexity_offset
        qp = base_qp + int(round(adjust))
        return max(10, min(51, qp))

    def update(self, actual_bits: int, frame_type: FrameType) -> None:
        """Update the rate control model after encoding a frame.

        Args:
            actual_bits: Number of bits actually used for this frame.
            frame_type: The frame type that was encoded.
        """
        self._frame_count += 1
        self._total_bits += actual_bits

        # Update virtual buffer.
        self._buffer_bits += actual_bits - self._bits_per_frame
        self._buffer_bits = max(0.0, min(self._buffer_bits, self._buffer_size))

        # Update GOP tracking.
        self._gop_bits_remaining -= actual_bits
        self._gop_frames_remaining -= 1
        if self._gop_frames_remaining <= 0:
            self._gop_bits_remaining = self._bits_per_frame * self._gop_size
            self._gop_frames_remaining = self._gop_size

        # Simple online alpha update.
        target = self._allocate_frame_bits(frame_type)
        if target > 0 and actual_bits > 0:
            ratio = actual_bits / target
            self._alpha *= (0.9 + 0.1 * ratio)
            self._alpha = max(0.1, min(self._alpha, 1000.0))

    def compute_lambda(self, qp: int) -> float:
        """Convert a QP value to a Lagrangian multiplier (lambda).

        Uses the empirical relationship:

            lambda = exp((QP - 13.7122) / 4.2005)

        Args:
            qp: Quantization parameter (0..51).

        Returns:
            The Lagrangian multiplier.
        """
        return math.exp((qp - 13.7122) / 4.2005)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _allocate_frame_bits(self, frame_type: FrameType) -> float:
        """Compute the target bit budget for a single frame.

        The budget is the per-frame average, scaled by the frame-type weight.

        Args:
            frame_type: I, P, or B.

        Returns:
            Target bits for this frame.
        """
        if frame_type == FrameType.I_FRAME:
            weight = self._WEIGHT_I
        elif frame_type == FrameType.P_FRAME:
            weight = self._WEIGHT_P
        else:
            weight = self._WEIGHT_B

        # Average weight across a typical GOP: 1 I + (gop-1) mix of P/B.
        avg_weight = (
            self._WEIGHT_I
            + (self._gop_size - 1) * (self._WEIGHT_P + self._WEIGHT_B) / 2.0
        ) / self._gop_size

        return self._bits_per_frame * (weight / avg_weight) if avg_weight > 0 else self._bits_per_frame

    def _lambda_to_qp(self, lam: float) -> int:
        """Convert lambda to QP using the inverse of :meth:`compute_lambda`.

        Args:
            lam: Lagrangian multiplier (must be > 0).

        Returns:
            Integer QP in [0, 51].
        """
        qp = 4.2005 * math.log(max(lam, 1e-10)) + 13.7122
        return max(0, min(51, int(round(qp))))
