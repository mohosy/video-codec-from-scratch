"""Main video encoder — H.264/AVC-inspired lossy video compression.

This module ties together all codec components (transform, quantization,
prediction, entropy coding, rate control) into a complete encoding pipeline
that converts a :class:`VideoSequence` into a compact :class:`EncodedStream`.

Encoding pipeline (per macroblock)
----------------------------------
1. **Prediction** — choose the best intra or inter prediction mode.
2. **Residual** — compute the difference between the original and predicted
   samples.
3. **Transform** — apply a 2-D DCT (or H.264 integer transform for 4x4
   sub-blocks) to decorrelate the residual.
4. **Quantization** — divide each coefficient by a QP-dependent step size
   and round to the nearest integer.
5. **Entropy coding** — encode the quantized coefficients and side
   information (motion vectors, modes) using CAVLC or CABAC.
6. **Reconstruction** — dequantize, inverse-transform, add prediction,
   and clip to produce the decoded reference frame (in-loop).
7. **Deblocking** — apply a simple low-pass filter along block boundaries
   to reduce blocking artefacts in the reference frame.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from codec.core.bitstream import BitstreamWriter
from codec.core.frame import (
    Block,
    Frame,
    FrameBuffer,
    FrameType,
    MacroBlock,
    VideoSequence,
    frame_to_macroblocks,
    macroblocks_to_frame,
)
from codec.core.rate_control import RateController
from codec.entropy.cabac import ExpGolombCoder
from codec.transform.dct import dct_2d, idct_2d


# ======================================================================
# Data structures
# ======================================================================

@dataclass
class EncoderConfig:
    """Configuration knobs for the video encoder.

    Attributes:
        width: Frame width in pixels (rounded up to multiple of 16).
        height: Frame height in pixels (rounded up to multiple of 16).
        qp: Base quantization parameter (0 = lossless, 51 = maximum
            compression).
        gop_size: Frames per Group of Pictures (distance between I-frames).
        b_frames: Number of consecutive B-frames between P-frames.
        search_method: Motion estimation algorithm ('diamond', 'full').
        search_range: Motion search range in pixels.
        deblocking: Whether to apply the in-loop deblocking filter.
        entropy_mode: Entropy coder to use ('cavlc' or 'cabac').
        block_size: Macroblock size in pixels (must be 16).
        subpixel: Enable half-pel motion estimation.
        rate_control: Enable rate control (adjusts QP per frame / MB).
        target_bitrate: Target bitrate in bps (used when rate_control=True).
        fps: Frame rate (used for rate control bit allocation).
    """

    width: int = 320
    height: int = 240
    qp: int = 28
    gop_size: int = 12
    b_frames: int = 2
    search_method: str = "diamond"
    search_range: int = 32
    deblocking: bool = True
    entropy_mode: str = "cavlc"
    block_size: int = 16
    subpixel: bool = True
    rate_control: bool = True
    target_bitrate: float = 500_000.0
    fps: float = 30.0


@dataclass
class EncodedMacroBlock:
    """Encoded representation of a single macroblock.

    Attributes:
        bits: Entropy-coded bit list.
        frame_type: Coding type used.
        qp: QP applied.
        prediction_mode: Prediction mode string.
        motion_vector: Motion vector (dx, dy) or None.
        num_bits: Total bits consumed.
    """

    bits: list[int]
    frame_type: FrameType
    qp: int
    prediction_mode: str
    motion_vector: Optional[Tuple[int, int]] = None
    num_bits: int = 0


@dataclass
class EncodedFrame:
    """Encoded representation of a single frame.

    Attributes:
        frame_type: I, P, or B.
        frame_index: Display-order index.
        encoded_mbs: List of encoded macroblocks.
        total_bits: Total bits for this frame.
        psnr: PSNR of the reconstructed frame versus the original.
        reconstructed: Reconstructed pixel array (for use as reference).
    """

    frame_type: FrameType
    frame_index: int
    encoded_mbs: list[EncodedMacroBlock]
    total_bits: int = 0
    psnr: float = 0.0
    reconstructed: Optional[np.ndarray] = None


@dataclass
class EncodedStream:
    """Complete encoded video bitstream.

    Attributes:
        encoded_data: Packed byte representation of the full stream.
        frame_sizes: Number of bits per frame.
        total_bits: Grand total bits.
        psnr_per_frame: PSNR for each frame.
        encoding_stats: Summary statistics.
        encoded_frames: Internal frame-level data (for the decoder).
    """

    encoded_data: bytes
    frame_sizes: list[int]
    total_bits: int
    psnr_per_frame: list[float]
    encoding_stats: "EncodingStats"
    encoded_frames: list[EncodedFrame] = field(default_factory=list)
    config: Optional[EncoderConfig] = None


@dataclass
class EncodingStats:
    """Summary statistics produced by the encoder.

    Attributes:
        total_frames: Total number of frames encoded.
        i_frames: Number of I-frames.
        p_frames: Number of P-frames.
        b_frames: Number of B-frames.
        total_bits: Total bits in the encoded stream.
        avg_psnr: Average PSNR across all frames (dB).
        avg_ssim: Average SSIM (placeholder — simplified computation).
        encoding_time: Wall-clock encoding time in seconds.
        bits_per_pixel: Average bits per pixel.
        compression_ratio: Ratio of raw size to encoded size.
    """

    total_frames: int = 0
    i_frames: int = 0
    p_frames: int = 0
    b_frames: int = 0
    total_bits: int = 0
    avg_psnr: float = 0.0
    avg_ssim: float = 0.0
    encoding_time: float = 0.0
    bits_per_pixel: float = 0.0
    compression_ratio: float = 0.0


# ======================================================================
# Quantization helpers
# ======================================================================

def _quantize(coefficients: np.ndarray, qp: int) -> np.ndarray:
    """Quantize DCT coefficients using a QP-dependent step size.

    The step size doubles roughly every 6 QP increments, following the
    H.264 convention.

    Args:
        coefficients: 2-D float array of DCT coefficients.
        qp: Quantization parameter (0..51).

    Returns:
        2-D int32 array of quantized coefficients.
    """
    step = _qp_to_step(qp)
    return np.round(coefficients / step).astype(np.int32)


def _dequantize(qcoeffs: np.ndarray, qp: int) -> np.ndarray:
    """Inverse quantization — multiply quantized coefficients by the step size.

    Args:
        qcoeffs: 2-D int32 array.
        qp: Quantization parameter.

    Returns:
        2-D float64 array of dequantized coefficients.
    """
    step = _qp_to_step(qp)
    return qcoeffs.astype(np.float64) * step


def _qp_to_step(qp: int) -> float:
    """Convert QP to a quantization step size.

    Uses the H.264 formula: step = 2^((QP - 4) / 6).

    Args:
        qp: Quantization parameter (0..51).

    Returns:
        Quantization step size (positive float).
    """
    return 2.0 ** ((qp - 4) / 6.0)


# ======================================================================
# Zig-zag scan order (for 8x8 blocks)
# ======================================================================

def _zigzag_order(n: int) -> list[tuple[int, int]]:
    """Generate zig-zag scan order for an NxN block.

    Args:
        n: Block dimension.

    Returns:
        List of (row, col) tuples in zig-zag order.
    """
    result: list[tuple[int, int]] = []
    for s in range(2 * n - 1):
        if s % 2 == 0:
            r = min(s, n - 1)
            c = s - r
            while r >= 0 and c < n:
                result.append((r, c))
                r -= 1
                c += 1
        else:
            c = min(s, n - 1)
            r = s - c
            while c >= 0 and r < n:
                result.append((r, c))
                r += 1
                c -= 1
    return result


# ======================================================================
# Motion estimation
# ======================================================================

def _compute_sad(block_a: np.ndarray, block_b: np.ndarray) -> float:
    """Sum of Absolute Differences between two blocks."""
    return float(np.sum(np.abs(block_a.astype(np.int32) - block_b.astype(np.int32))))


def _motion_search_diamond(
    current_block: np.ndarray,
    ref_frame: np.ndarray,
    bx: int,
    by: int,
    block_size: int,
    search_range: int,
) -> Tuple[int, int, float]:
    """Diamond search for motion estimation.

    Performs a multi-step search using a diamond pattern around the origin,
    converging to the best integer-pel motion vector.

    Args:
        current_block: The block to match (block_size x block_size).
        ref_frame: Reference frame pixel array.
        bx: Block x-position in the current frame.
        by: Block y-position in the current frame.
        block_size: Size of the block.
        search_range: Maximum search displacement.

    Returns:
        Tuple of (best_dx, best_dy, best_sad).
    """
    ref_h, ref_w = ref_frame.shape[:2]
    best_dx, best_dy = 0, 0
    best_sad = float("inf")

    # Large diamond pattern offsets.
    large_diamond = [(0, -2), (0, 2), (-2, 0), (2, 0),
                     (-1, -1), (-1, 1), (1, -1), (1, 1)]
    # Small diamond pattern offsets.
    small_diamond = [(0, -1), (0, 1), (-1, 0), (1, 0)]

    cx, cy = 0, 0

    # Large diamond search.
    for _ in range(search_range // 2):
        moved = False
        for ddx, ddy in large_diamond:
            dx, dy = cx + ddx, cy + ddy
            if abs(dx) > search_range or abs(dy) > search_range:
                continue
            rx, ry = bx + dx, by + dy
            if rx < 0 or ry < 0 or rx + block_size > ref_w or ry + block_size > ref_h:
                continue
            ref_block = ref_frame[ry : ry + block_size, rx : rx + block_size]
            sad = _compute_sad(current_block, ref_block)
            if sad < best_sad:
                best_sad = sad
                best_dx, best_dy = dx, dy
                moved = True
        if not moved or (best_dx == cx and best_dy == cy):
            break
        cx, cy = best_dx, best_dy

    # Small diamond refinement.
    for ddx, ddy in small_diamond:
        dx, dy = cx + ddx, cy + ddy
        rx, ry = bx + dx, by + dy
        if rx < 0 or ry < 0 or rx + block_size > ref_w or ry + block_size > ref_h:
            continue
        ref_block = ref_frame[ry : ry + block_size, rx : rx + block_size]
        sad = _compute_sad(current_block, ref_block)
        if sad < best_sad:
            best_sad = sad
            best_dx, best_dy = dx, dy

    return best_dx, best_dy, best_sad


def _halfpel_refine(
    current_block: np.ndarray,
    ref_frame: np.ndarray,
    bx: int,
    by: int,
    mv_x: int,
    mv_y: int,
    block_size: int,
) -> Tuple[float, float, float]:
    """Half-pixel motion vector refinement via bilinear interpolation.

    Tests the 8 half-pel neighbours around the integer-pel best match and
    returns the best half-pel MV.

    Args:
        current_block: Original block.
        ref_frame: Reference frame.
        bx, by: Block position.
        mv_x, mv_y: Best integer-pel MV.
        block_size: Block size.

    Returns:
        (best_hx, best_hy, best_sad) — half-pel MV components as floats.
    """
    ref_h, ref_w = ref_frame.shape[:2]
    best_hx, best_hy = float(mv_x), float(mv_y)
    best_sad = float("inf")

    halfpel_offsets = [
        (-0.5, -0.5), (-0.5, 0), (-0.5, 0.5),
        (0, -0.5),               (0, 0.5),
        (0.5, -0.5),  (0.5, 0),  (0.5, 0.5),
        (0, 0),
    ]

    for dhx, dhy in halfpel_offsets:
        hx = mv_x + dhx
        hy = mv_y + dhy
        rx = bx + hx
        ry = by + hy

        # Need at least (block_size+1) samples for bilinear interpolation.
        irx, iry = int(np.floor(rx)), int(np.floor(ry))
        if irx < 0 or iry < 0 or irx + block_size >= ref_w or iry + block_size >= ref_h:
            continue

        fx = rx - irx
        fy = ry - iry

        if fx == 0.0 and fy == 0.0:
            ref_block = ref_frame[iry : iry + block_size, irx : irx + block_size].astype(np.float64)
        else:
            # Bilinear interpolation.
            top_left = ref_frame[iry : iry + block_size, irx : irx + block_size].astype(np.float64)
            top_right = ref_frame[iry : iry + block_size, irx + 1 : irx + 1 + block_size].astype(np.float64)
            bot_left = ref_frame[iry + 1 : iry + 1 + block_size, irx : irx + block_size].astype(np.float64)
            bot_right = ref_frame[iry + 1 : iry + 1 + block_size, irx + 1 : irx + 1 + block_size].astype(np.float64)

            if top_right.shape != (block_size, block_size) or bot_left.shape != (block_size, block_size) or bot_right.shape != (block_size, block_size):
                continue

            ref_block = (
                (1 - fx) * (1 - fy) * top_left
                + fx * (1 - fy) * top_right
                + (1 - fx) * fy * bot_left
                + fx * fy * bot_right
            )

        sad = _compute_sad(current_block, ref_block)
        if sad < best_sad:
            best_sad = sad
            best_hx, best_hy = hx, hy

    return best_hx, best_hy, best_sad


# ======================================================================
# Intra prediction
# ======================================================================

def _intra_predict_dc(block_size: int, top: Optional[np.ndarray], left: Optional[np.ndarray]) -> np.ndarray:
    """DC intra prediction — fill with average of boundary samples."""
    values: list[float] = []
    if top is not None:
        values.extend(top.flatten().tolist())
    if left is not None:
        values.extend(left.flatten().tolist())
    dc = int(round(np.mean(values))) if values else 128
    return np.full((block_size, block_size), dc, dtype=np.float64)


def _intra_predict_horizontal(block_size: int, left: Optional[np.ndarray]) -> np.ndarray:
    """Horizontal intra prediction — replicate left column across each row."""
    if left is None:
        return np.full((block_size, block_size), 128, dtype=np.float64)
    pred = np.zeros((block_size, block_size), dtype=np.float64)
    for r in range(block_size):
        pred[r, :] = left[r] if r < len(left) else 128
    return pred


def _intra_predict_vertical(block_size: int, top: Optional[np.ndarray]) -> np.ndarray:
    """Vertical intra prediction — replicate top row down each column."""
    if top is None:
        return np.full((block_size, block_size), 128, dtype=np.float64)
    pred = np.zeros((block_size, block_size), dtype=np.float64)
    for c in range(block_size):
        pred[:, c] = top[c] if c < len(top) else 128
    return pred


# ======================================================================
# Deblocking filter
# ======================================================================

def _deblock_frame(pixels: np.ndarray, block_size: int, strength: int = 2) -> np.ndarray:
    """Apply a simple in-loop deblocking filter along block boundaries.

    A 3-tap low-pass filter is applied to pixel rows/columns that straddle
    a block boundary, reducing blocking artefacts in the reference frame.

    Args:
        pixels: 2-D uint8 pixel array (modified in-place for efficiency).
        block_size: Size of the macroblocks.
        strength: Filter strength (number of boundary pixels to filter).

    Returns:
        Filtered pixel array.
    """
    out = pixels.astype(np.float64).copy()
    h, w = out.shape

    # Vertical boundaries.
    for x in range(block_size, w, block_size):
        for d in range(1, strength + 1):
            if x - d >= 0 and x + d - 1 < w:
                left = out[:, x - d]
                right = out[:, x + d - 1]
                avg = (left + right) / 2.0
                alpha = 0.4 / d
                out[:, x - d] = left + alpha * (avg - left)
                out[:, x + d - 1] = right + alpha * (avg - right)

    # Horizontal boundaries.
    for y in range(block_size, h, block_size):
        for d in range(1, strength + 1):
            if y - d >= 0 and y + d - 1 < h:
                top = out[y - d, :]
                bot = out[y + d - 1, :]
                avg = (top + bot) / 2.0
                alpha = 0.4 / d
                out[y - d, :] = top + alpha * (avg - top)
                out[y + d - 1, :] = bot + alpha * (avg - bot)

    return np.clip(out, 0, 255).astype(np.uint8)


# ======================================================================
# PSNR
# ======================================================================

def _compute_psnr(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio in dB."""
    mse = np.mean((original.astype(np.float64) - reconstructed.astype(np.float64)) ** 2)
    if mse < 1e-10:
        return 100.0
    return float(10.0 * np.log10(255.0 ** 2 / mse))


# ======================================================================
# Video Encoder
# ======================================================================

class VideoEncoder:
    """Main video encoder — converts a :class:`VideoSequence` to an :class:`EncodedStream`.

    The encoder processes each frame in coding order (I-P-B-B-P-...),
    performing prediction, transform, quantization, and entropy coding.
    Reconstructed frames are stored in a decoded picture buffer for use
    as references by subsequent frames.

    Args:
        config: Encoder configuration.
    """

    def __init__(self, config: EncoderConfig) -> None:
        self._config = config
        self._frame_buffer = FrameBuffer(max_size=5)
        self._rate_ctrl: Optional[RateController] = None
        if config.rate_control:
            self._rate_ctrl = RateController(
                target_bitrate=config.target_bitrate,
                fps=config.fps,
                gop_size=config.gop_size,
                initial_qp=config.qp,
            )
        self._zigzag = _zigzag_order(config.block_size)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def encode(self, sequence: VideoSequence) -> EncodedStream:
        """Encode a full video sequence.

        Args:
            sequence: Input video sequence.

        Returns:
            Encoded stream with bitstream data and statistics.
        """
        t0 = time.time()
        config = self._config
        self._frame_buffer = FrameBuffer(max_size=5)

        # Assign frame types according to GOP structure.
        frames = list(sequence.frames)
        self._assign_frame_types(frames)

        # Determine coding order: encode reference frames before B-frames.
        coding_order = self._compute_coding_order(frames)

        encoded_frames: list[EncodedFrame] = []
        frame_sizes: list[int] = []
        psnr_values: list[float] = []
        total_bits = 0
        stats = EncodingStats()

        for display_idx in coding_order:
            frame = frames[display_idx]
            enc_frame = self.encode_frame(frame, self._frame_buffer)
            encoded_frames.append(enc_frame)
            frame_sizes.append(enc_frame.total_bits)
            psnr_values.append(enc_frame.psnr)
            total_bits += enc_frame.total_bits

            # Count frame types.
            if frame.frame_type == FrameType.I_FRAME:
                stats.i_frames += 1
            elif frame.frame_type == FrameType.P_FRAME:
                stats.p_frames += 1
            else:
                stats.b_frames += 1

            # Store reconstructed frame in buffer for reference.
            if enc_frame.reconstructed is not None and frame.frame_type != FrameType.B_FRAME:
                ref_frame = Frame(
                    pixels=enc_frame.reconstructed,
                    frame_type=frame.frame_type,
                    index=frame.index,
                    width=frame.width,
                    height=frame.height,
                    is_reference=True,
                )
                self._frame_buffer.add(ref_frame)

        # Reorder encoded frames back to display order.
        encoded_frames_display = sorted(encoded_frames, key=lambda ef: ef.frame_index)

        # Pack into bitstream.
        writer = BitstreamWriter()
        # Header: width, height, num_frames, qp, gop_size.
        writer.write_unsigned(config.width, 16)
        writer.write_unsigned(config.height, 16)
        writer.write_unsigned(len(frames), 16)
        writer.write_unsigned(config.qp, 8)
        writer.write_unsigned(config.gop_size, 8)

        for ef in encoded_frames_display:
            # Frame header: type, index, num_mbs.
            writer.write_unsigned(ef.frame_type.value, 2)
            writer.write_unsigned(ef.frame_index, 16)
            writer.write_unsigned(len(ef.encoded_mbs), 16)
            for emb in ef.encoded_mbs:
                # MB header.
                writer.write_unsigned(emb.frame_type.value, 2)
                writer.write_unsigned(emb.qp, 6)
                # Prediction mode (simplified: 0=dc, 1=horiz, 2=vert, 3=inter).
                mode_map = {"intra_dc": 0, "intra_horizontal": 1, "intra_vertical": 2, "inter": 3}
                mode_val = mode_map.get(emb.prediction_mode, 0)
                writer.write_unsigned(mode_val, 2)
                # Motion vector.
                if emb.motion_vector is not None:
                    writer.write_bit(1)
                    writer.write_signed_exp_golomb(emb.motion_vector[0])
                    writer.write_signed_exp_golomb(emb.motion_vector[1])
                else:
                    writer.write_bit(0)
                # Coefficient bits.
                writer.write_unsigned(len(emb.bits), 16)
                for b in emb.bits:
                    writer.write_bit(b)

        encoded_data = writer.flush()

        # Finalise stats.
        elapsed = time.time() - t0
        stats.total_frames = len(frames)
        stats.total_bits = total_bits
        stats.avg_psnr = float(np.mean(psnr_values)) if psnr_values else 0.0
        stats.encoding_time = elapsed
        raw_bits = config.width * config.height * 8 * len(frames)
        stats.bits_per_pixel = total_bits / max(config.width * config.height * len(frames), 1)
        stats.compression_ratio = raw_bits / max(total_bits, 1)

        return EncodedStream(
            encoded_data=encoded_data,
            frame_sizes=frame_sizes,
            total_bits=total_bits,
            psnr_per_frame=psnr_values,
            encoding_stats=stats,
            encoded_frames=encoded_frames_display,
            config=config,
        )

    def encode_frame(self, frame: Frame, frame_buffer: FrameBuffer) -> EncodedFrame:
        """Encode a single frame.

        Args:
            frame: The frame to encode.
            frame_buffer: Buffer of decoded reference frames.

        Returns:
            Encoded frame data.
        """
        config = self._config
        block_size = config.block_size

        # Determine QP for this frame.
        if self._rate_ctrl is not None:
            qp = self._rate_ctrl.get_frame_qp(frame.frame_type)
        else:
            qp = config.qp

        # Partition frame into macroblocks.
        mbs = frame_to_macroblocks(frame, block_size)

        encoded_mbs: list[EncodedMacroBlock] = []
        total_bits = 0

        # Get reference frames.
        ref_prev = frame_buffer.get_previous()
        ref_future = frame_buffer.get_future()

        reconstructed = np.zeros_like(frame.pixels, dtype=np.float64)

        for mb_idx, mb in enumerate(mbs):
            blk = mb.luma_blocks[0]
            bx, by = blk.x, blk.y
            current_block = blk.data.copy()

            # MB-level QP adjustment.
            mb_variance = float(np.var(current_block))
            max_var = 2000.0
            mb_complexity = min(mb_variance / max_var, 1.0)
            if self._rate_ctrl is not None:
                mb_qp = self._rate_ctrl.get_mb_qp(qp, mb_complexity, 0.5)
            else:
                mb_qp = qp

            emb = self.encode_macroblock(
                current_block, frame, ref_prev, ref_future,
                bx, by, block_size, mb_qp, reconstructed,
            )
            encoded_mbs.append(emb)
            total_bits += emb.num_bits

        # Assemble reconstructed frame.
        h, w = frame.pixels.shape[:2]
        recon = np.clip(reconstructed[:h, :w], 0, 255).astype(np.uint8)

        # Apply deblocking filter.
        if config.deblocking:
            recon = _deblock_frame(recon, block_size)

        # Compute PSNR.
        psnr = _compute_psnr(frame.pixels, recon)

        # Update rate controller.
        if self._rate_ctrl is not None:
            self._rate_ctrl.update(total_bits, frame.frame_type)

        return EncodedFrame(
            frame_type=frame.frame_type,
            frame_index=frame.index,
            encoded_mbs=encoded_mbs,
            total_bits=total_bits,
            psnr=psnr,
            reconstructed=recon,
        )

    def encode_macroblock(
        self,
        current_block: np.ndarray,
        frame: Frame,
        ref_prev: Optional[Frame],
        ref_future: Optional[Frame],
        bx: int,
        by: int,
        block_size: int,
        qp: int,
        reconstructed: np.ndarray,
    ) -> EncodedMacroBlock:
        """Encode a single macroblock.

        Chooses the best prediction mode (intra DC/H/V or inter), computes
        the residual, transforms, quantizes, entropy codes, then reconstructs.

        Args:
            current_block: Original pixel data (block_size x block_size).
            frame: The frame being encoded (for neighbours).
            ref_prev: Previous reference frame (or None).
            ref_future: Future reference frame (or None for I/P).
            bx, by: Block position.
            block_size: Block size.
            qp: Quantization parameter.
            reconstructed: Partially-built reconstructed frame (written in-place).

        Returns:
            Encoded macroblock.
        """
        config = self._config
        best_mode = "intra_dc"
        best_mv: Optional[Tuple[int, int]] = None
        best_cost = float("inf")
        best_pred = np.full_like(current_block, 128, dtype=np.float64)

        # --- Intra prediction candidates ---
        # Get boundary samples from already-reconstructed neighbours.
        top = reconstructed[by - 1, bx : bx + block_size] if by > 0 else None
        left = reconstructed[by : by + block_size, bx - 1] if bx > 0 else None

        intra_modes = [
            ("intra_dc", _intra_predict_dc(block_size, top, left)),
            ("intra_horizontal", _intra_predict_horizontal(block_size, left)),
            ("intra_vertical", _intra_predict_vertical(block_size, top)),
        ]

        for mode_name, pred in intra_modes:
            cost = _compute_sad(current_block, pred)
            if cost < best_cost:
                best_cost = cost
                best_mode = mode_name
                best_pred = pred

        # --- Inter prediction (P/B frames) ---
        if frame.frame_type in (FrameType.P_FRAME, FrameType.B_FRAME) and ref_prev is not None:
            ref_pixels = ref_prev.pixels
            dx, dy, inter_sad = _motion_search_diamond(
                current_block, ref_pixels, bx, by, block_size, config.search_range,
            )

            # Half-pel refinement.
            if config.subpixel:
                hx, hy, hp_sad = _halfpel_refine(
                    current_block, ref_pixels, bx, by, dx, dy, block_size,
                )
                # Use integer-pel for simplicity in reconstruction.
                if hp_sad < inter_sad:
                    inter_sad = hp_sad

            # Compare inter cost with best intra (with a bias toward inter).
            inter_bias = 0.9  # slightly prefer inter
            if inter_sad * inter_bias < best_cost:
                best_cost = inter_sad
                best_mode = "inter"
                best_mv = (int(dx), int(dy))
                # Motion-compensated prediction.
                rx, ry = bx + dx, by + dy
                rx = max(0, min(rx, ref_pixels.shape[1] - block_size))
                ry = max(0, min(ry, ref_pixels.shape[0] - block_size))
                best_pred = ref_pixels[ry : ry + block_size, rx : rx + block_size].astype(np.float64)

        # --- Residual, transform, quantize ---
        residual = current_block - best_pred
        coeffs = dct_2d(residual)
        qcoeffs = _quantize(coeffs, qp)

        # --- Entropy code (zig-zag scan → Exp-Golomb) ---
        zz = _zigzag_order(block_size)
        scanned = np.array([int(qcoeffs[r, c]) for r, c in zz], dtype=np.int32)

        bits: list[int] = []
        eg = ExpGolombCoder()
        for val in scanned:
            bits.extend(eg.encode_signed(int(val)))

        # --- Reconstruction (in-loop) ---
        recon_coeffs = _dequantize(qcoeffs, qp)
        recon_residual = idct_2d(recon_coeffs)
        recon_residual = np.nan_to_num(recon_residual, nan=0.0, posinf=0.0, neginf=0.0)
        recon_block = best_pred + recon_residual
        recon_block = np.clip(recon_block, 0, 255)

        # Write into the reconstructed frame.
        end_y = min(by + block_size, reconstructed.shape[0])
        end_x = min(bx + block_size, reconstructed.shape[1])
        reconstructed[by:end_y, bx:end_x] = recon_block[: end_y - by, : end_x - bx]

        return EncodedMacroBlock(
            bits=bits,
            frame_type=frame.frame_type if best_mode == "inter" else FrameType.I_FRAME,
            qp=qp,
            prediction_mode=best_mode,
            motion_vector=best_mv,
            num_bits=len(bits),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _assign_frame_types(self, frames: list[Frame]) -> None:
        """Assign I/P/B frame types according to the GOP structure.

        GOP pattern: I P B B P B B P ... I
        """
        gop = self._config.gop_size
        b_count = self._config.b_frames

        for i, frame in enumerate(frames):
            pos_in_gop = i % gop
            if pos_in_gop == 0:
                frame.frame_type = FrameType.I_FRAME
            else:
                # Determine if this is a P or B position.
                # P-frames occur every (b_count + 1) frames within the GOP.
                p_interval = b_count + 1
                if p_interval <= 1 or pos_in_gop % p_interval == 0:
                    frame.frame_type = FrameType.P_FRAME
                else:
                    frame.frame_type = FrameType.B_FRAME

    def _compute_coding_order(self, frames: list[Frame]) -> list[int]:
        """Compute encoding order — reference frames before B-frames.

        For simplicity: encode all I and P frames first within each GOP,
        then the B-frames.  This ensures references are available.

        Returns:
            List of display-order indices in coding order.
        """
        gop = self._config.gop_size
        coding_order: list[int] = []
        n = len(frames)

        for gop_start in range(0, n, gop):
            gop_end = min(gop_start + gop, n)
            # Collect reference (I/P) and non-reference (B) indices.
            refs: list[int] = []
            b_list: list[int] = []
            for i in range(gop_start, gop_end):
                if frames[i].frame_type == FrameType.B_FRAME:
                    b_list.append(i)
                else:
                    refs.append(i)
            coding_order.extend(refs)
            coding_order.extend(b_list)

        return coding_order
