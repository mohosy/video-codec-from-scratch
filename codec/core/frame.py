"""Frame data structures for the video codec.

This module defines the fundamental data structures used throughout the codec
pipeline: frames, macroblocks, blocks, and video sequences.  The design mirrors
the H.264/AVC specification where a picture is partitioned into 16x16
macroblocks, each of which may be further subdivided into smaller block sizes
for transform coding.

Key concepts
------------
* **Frame** — a single picture in the video, stored as a grayscale (luma-only)
  NumPy array of ``uint8`` pixels.
* **MacroBlock** — a 16x16 region of a frame that is the basic unit of
  prediction, transform, and quantization.
* **Block** — a sub-partition of a macroblock (typically 8x8 or 4x4) used for
  the DCT/quantization stage.
* **FrameBuffer** — a ring-buffer of decoded reference frames used by the
  motion-compensated prediction loop.
* **VideoSequence** — an ordered list of frames with associated metadata (size,
  frame rate, etc.).
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class FrameType(enum.Enum):
    """Slice / frame coding type, following the H.264 naming convention.

    * ``I_FRAME`` — Intra-coded: every macroblock is predicted from
      spatially-neighbouring samples within the *same* frame.  No temporal
      prediction is used, so I-frames can be decoded independently and serve
      as random-access points.
    * ``P_FRAME`` — Predictive-coded: macroblocks may reference a single
      *past* reference frame via motion-compensated prediction.  Residuals
      (prediction errors) are transform-coded and transmitted.
    * ``B_FRAME`` — Bi-predictive-coded: macroblocks may reference *two*
      reference frames (one past, one future) and use a weighted average for
      prediction, yielding higher compression at the cost of latency and
      complexity.
    """

    I_FRAME = 0
    P_FRAME = 1
    B_FRAME = 2


# ---------------------------------------------------------------------------
# Core data containers
# ---------------------------------------------------------------------------

@dataclass
class Block:
    """A single spatial block of pixel or coefficient data.

    Parameters
    ----------
    data : np.ndarray
        2-D array (rows x cols) holding either pixel values or transform
        coefficients.  The dtype depends on the stage of the pipeline
        (``uint8`` for pixels, ``float64`` or ``int32`` for coefficients).
    x : int
        Horizontal offset (in pixels) of this block within the frame.
    y : int
        Vertical offset (in pixels) of this block within the frame.
    size : int
        Width (and height) of the block in pixels.  Default is 16 (one full
        macroblock).  Common sub-block sizes are 8 and 4.
    """

    data: np.ndarray
    x: int
    y: int
    size: int = 16


@dataclass
class MacroBlock:
    """A 16x16 macroblock — the fundamental coding unit.

    In H.264, every 16x16 region of the frame is processed as a macroblock.
    Depending on the coding decisions made by the encoder, a macroblock stores
    prediction information (mode, motion vector, reference index) together
    with the quantized transform-domain residual.

    Parameters
    ----------
    luma_blocks : list[Block]
        Sub-blocks that tile the macroblock's luma channel.  Typically either
        a single 16x16 block or four 8x8 blocks (or sixteen 4x4 blocks).
    frame_type : FrameType
        The coding type used for this macroblock (can differ from the slice
        type when, e.g., an I-macroblock appears inside a P-slice).
    qp : int
        Quantization parameter (0–51) controlling the quantization step size.
    motion_vector : tuple[int, int] | None
        ``(dx, dy)`` displacement in integer-pixel units pointing into the
        reference frame.  ``None`` for intra-coded macroblocks.
    reference_frame_idx : int | None
        Index into the decoded-picture buffer identifying the reference
        frame.  ``None`` for intra-coded macroblocks.
    prediction_mode : str
        Human-readable label for the prediction mode, e.g. ``"intra_dc"``,
        ``"intra_horizontal"``, ``"inter_copy"``, ``"inter_residual"``.
    residual : np.ndarray | None
        2-D array of prediction residuals (original minus predicted) *before*
        transform and quantization.  May be ``None`` if not yet computed.
    reconstructed : np.ndarray | None
        2-D array of reconstructed pixel values (predicted plus decoded
        residual).  Populated during the decoding / reconstruction loop.
    """

    luma_blocks: List[Block]
    frame_type: FrameType
    qp: int = 26
    motion_vector: Optional[Tuple[int, int]] = None
    reference_frame_idx: Optional[int] = None
    prediction_mode: str = "intra_dc"
    residual: Optional[np.ndarray] = None
    reconstructed: Optional[np.ndarray] = None


@dataclass
class Frame:
    """A single video frame (grayscale / luma only).

    Parameters
    ----------
    pixels : np.ndarray
        2-D ``uint8`` array of shape ``(height, width)``.
    frame_type : FrameType
        Coding type assigned to this frame by the GOP structure.
    index : int
        Display-order index of this frame within the sequence.
    width : int
        Frame width in pixels (must be a multiple of 16 for simplicity).
    height : int
        Frame height in pixels (must be a multiple of 16 for simplicity).
    macroblocks : list[MacroBlock]
        Macroblock grid, filled in during encoding.
    is_reference : bool
        Whether this frame is stored in the decoded-picture buffer for use
        as a reference by future frames.
    """

    pixels: np.ndarray
    frame_type: FrameType
    index: int
    width: int
    height: int
    macroblocks: List[MacroBlock] = field(default_factory=list)
    is_reference: bool = True


# ---------------------------------------------------------------------------
# Frame buffer (decoded picture buffer / DPB)
# ---------------------------------------------------------------------------

class FrameBuffer:
    """Ring buffer of decoded reference frames.

    In a real H.264 decoder the *decoded picture buffer* (DPB) holds
    short-term and long-term reference pictures.  This simplified version
    keeps the most recent ``max_size`` frames in a circular buffer.

    Parameters
    ----------
    max_size : int
        Maximum number of reference frames to retain.  In H.264 Baseline
        profile this is typically 1–16.
    """

    def __init__(self, max_size: int = 5) -> None:
        self._max_size: int = max_size
        self._frames: List[Frame] = []

    # -- Mutators -----------------------------------------------------------

    def add(self, frame: Frame) -> None:
        """Append *frame* to the buffer, evicting the oldest if full."""
        if len(self._frames) >= self._max_size:
            self._frames.pop(0)
        self._frames.append(frame)

    # -- Accessors ----------------------------------------------------------

    def get(self, idx: int) -> Optional[Frame]:
        """Return the reference frame at position *idx* (0 = oldest).

        Returns ``None`` if *idx* is out of range.
        """
        if 0 <= idx < len(self._frames):
            return self._frames[idx]
        return None

    def get_previous(self) -> Optional[Frame]:
        """Return the most recently added frame, or ``None`` if empty."""
        return self._frames[-1] if self._frames else None

    def get_future(self) -> Optional[Frame]:
        """Return the *earliest* (oldest) frame still in the buffer.

        In a B-frame scenario the "future" reference is the frame that
        comes *after* the current frame in display order but has already
        been decoded and inserted into the buffer.  Because this simplified
        codec always decodes references first, the oldest buffered frame is
        the closest approximation.
        """
        return self._frames[0] if self._frames else None

    def __len__(self) -> int:
        return len(self._frames)

    def __repr__(self) -> str:  # pragma: no cover
        return f"FrameBuffer(max_size={self._max_size}, count={len(self._frames)})"


# ---------------------------------------------------------------------------
# Video sequence
# ---------------------------------------------------------------------------

@dataclass
class VideoSequence:
    """An ordered collection of frames with global metadata.

    Parameters
    ----------
    frames : list[Frame]
        The frames that make up the sequence (in display order).
    width : int
        Common width of every frame in the sequence.
    height : int
        Common height of every frame in the sequence.
    fps : float
        Playback frame rate (frames per second).
    num_frames : int
        Total number of frames (== ``len(frames)``).
    """

    frames: List[Frame]
    width: int
    height: int
    fps: float = 30.0
    num_frames: int = 0


# ---------------------------------------------------------------------------
# Helper: frame <-> macroblock conversion
# ---------------------------------------------------------------------------

def frame_to_macroblocks(frame: Frame, block_size: int = 16) -> List[MacroBlock]:
    """Partition a frame into a regular grid of macroblocks.

    The frame's pixel array is sliced into non-overlapping ``block_size x
    block_size`` tiles, scanning in raster order (left-to-right, top-to-
    bottom).  Each tile is wrapped in a :class:`MacroBlock` with a single
    :class:`Block` entry in ``luma_blocks``.

    Parameters
    ----------
    frame : Frame
        Source frame whose ``pixels`` array will be partitioned.
    block_size : int
        Side length of each macroblock (default 16).  The frame dimensions
        must be exact multiples of *block_size*; if not, the frame is
        right/bottom-padded with zeros.

    Returns
    -------
    list[MacroBlock]
        Macroblocks in raster-scan order.
    """
    pixels = frame.pixels
    h, w = pixels.shape[:2]

    # Pad if necessary so dimensions are multiples of block_size
    pad_h = (block_size - h % block_size) % block_size
    pad_w = (block_size - w % block_size) % block_size
    if pad_h or pad_w:
        pixels = np.pad(pixels, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)

    macroblocks: List[MacroBlock] = []
    for y in range(0, pixels.shape[0], block_size):
        for x in range(0, pixels.shape[1], block_size):
            block_data = pixels[y : y + block_size, x : x + block_size].astype(np.float64)
            block = Block(data=block_data, x=x, y=y, size=block_size)
            mb = MacroBlock(
                luma_blocks=[block],
                frame_type=frame.frame_type,
                qp=26,
                prediction_mode="intra_dc",
            )
            macroblocks.append(mb)

    return macroblocks


def macroblocks_to_frame(
    macroblocks: List[MacroBlock],
    width: int,
    height: int,
) -> np.ndarray:
    """Reconstruct a 2-D pixel array from a list of macroblocks.

    Each macroblock's ``reconstructed`` field is read (falling back to the
    first ``luma_blocks`` entry if ``reconstructed`` is ``None``) and placed
    at the correct spatial position determined by the block's ``(x, y)``
    coordinates.

    Parameters
    ----------
    macroblocks : list[MacroBlock]
        Macroblocks in any order (position is encoded in each block).
    width : int
        Output frame width in pixels.
    height : int
        Output frame height in pixels.

    Returns
    -------
    np.ndarray
        Reconstructed 2-D ``uint8`` array of shape ``(height, width)``.
    """
    frame = np.zeros((height, width), dtype=np.uint8)

    for mb in macroblocks:
        if mb.reconstructed is not None:
            data = mb.reconstructed
            # Determine position from first luma block
            bx = mb.luma_blocks[0].x
            by = mb.luma_blocks[0].y
            bs = mb.luma_blocks[0].size
        elif mb.luma_blocks:
            blk = mb.luma_blocks[0]
            data = blk.data
            bx, by, bs = blk.x, blk.y, blk.size
        else:
            continue

        # Clip to frame boundaries
        end_y = min(by + bs, height)
        end_x = min(bx + bs, width)
        region = data[: end_y - by, : end_x - bx]
        frame[by:end_y, bx:end_x] = np.clip(region, 0, 255).astype(np.uint8)

    return frame


# ---------------------------------------------------------------------------
# Synthetic test-sequence generator
# ---------------------------------------------------------------------------

def create_test_sequence(
    width: int = 320,
    height: int = 240,
    num_frames: int = 30,
    pattern: str = "moving_blocks",
) -> VideoSequence:
    """Generate a synthetic grayscale video for codec testing.

    The generated content is designed so that motion estimation, transform
    coding, and quantization have realistic-ish signals to work with.

    Supported patterns
    ------------------
    ``'moving_blocks'``
        Several rectangles of varying brightness translate linearly across
        the frame, each with a unique velocity.  This exercises translational
        motion estimation.
    ``'zoom'``
        A centred rectangle expands and contracts over time, exercising
        scaling / non-translational motion.
    ``'pan'``
        A large chequerboard texture scrolls horizontally, simulating a
        panning camera.
    ``'static'``
        A still image (gradient + grid) with no temporal change.  Useful for
        verifying pure intra-coding paths.

    Parameters
    ----------
    width : int
        Frame width (will be rounded up to a multiple of 16).
    height : int
        Frame height (will be rounded up to a multiple of 16).
    num_frames : int
        Number of frames in the sequence.
    pattern : str
        One of ``'moving_blocks'``, ``'zoom'``, ``'pan'``, ``'static'``.

    Returns
    -------
    VideoSequence
        A fully populated sequence ready for encoding.
    """
    # Round up to multiples of 16
    width = ((width + 15) // 16) * 16
    height = ((height + 15) // 16) * 16

    frames: List[Frame] = []

    if pattern == "moving_blocks":
        # Define a handful of rectangles with (x, y, w, h, vx, vy, intensity)
        rects = [
            [30, 20, 60, 40, 3, 2, 200],
            [200, 100, 40, 50, -2, 1, 150],
            [100, 150, 80, 30, 1, -1, 180],
            [50, 50, 50, 50, 2, 3, 120],
        ]
        for i in range(num_frames):
            img = np.full((height, width), 32, dtype=np.uint8)
            for r in rects:
                rx = int(r[0] + r[4] * i) % width
                ry = int(r[1] + r[5] * i) % height
                rw, rh, intensity = int(r[2]), int(r[3]), int(r[6])
                x1, y1 = max(rx, 0), max(ry, 0)
                x2, y2 = min(rx + rw, width), min(ry + rh, height)
                if x2 > x1 and y2 > y1:
                    img[y1:y2, x1:x2] = intensity
            ftype = FrameType.I_FRAME if i % 10 == 0 else FrameType.P_FRAME
            frames.append(Frame(pixels=img, frame_type=ftype, index=i, width=width, height=height))

    elif pattern == "zoom":
        cx, cy = width // 2, height // 2
        for i in range(num_frames):
            img = np.full((height, width), 40, dtype=np.uint8)
            phase = np.sin(2.0 * np.pi * i / max(num_frames, 1))
            half_size = int(30 + 60 * (0.5 + 0.5 * phase))
            x1, y1 = max(cx - half_size, 0), max(cy - half_size, 0)
            x2, y2 = min(cx + half_size, width), min(cy + half_size, height)
            img[y1:y2, x1:x2] = 220
            ftype = FrameType.I_FRAME if i % 10 == 0 else FrameType.P_FRAME
            frames.append(Frame(pixels=img, frame_type=ftype, index=i, width=width, height=height))

    elif pattern == "pan":
        # Create a wide chequerboard texture, then crop a window that slides
        tile = 32
        tex_w = width * 3
        texture = np.zeros((height, tex_w), dtype=np.uint8)
        for ty in range(0, height, tile):
            for tx in range(0, tex_w, tile):
                if ((ty // tile) + (tx // tile)) % 2 == 0:
                    texture[ty : ty + tile, tx : tx + tile] = 200
                else:
                    texture[ty : ty + tile, tx : tx + tile] = 60
        for i in range(num_frames):
            offset = int(i * 4) % (tex_w - width)
            img = texture[:, offset : offset + width].copy()
            ftype = FrameType.I_FRAME if i % 10 == 0 else FrameType.P_FRAME
            frames.append(Frame(pixels=img, frame_type=ftype, index=i, width=width, height=height))

    elif pattern == "static":
        # Gradient + grid
        yy, xx = np.mgrid[0:height, 0:width]
        base = ((xx * 255) // max(width - 1, 1)).astype(np.uint8)
        grid = np.zeros_like(base)
        grid[::16, :] = 128
        grid[:, ::16] = 128
        img = np.clip(base.astype(np.int16) + grid.astype(np.int16), 0, 255).astype(np.uint8)
        for i in range(num_frames):
            frames.append(Frame(
                pixels=img.copy(),
                frame_type=FrameType.I_FRAME,
                index=i,
                width=width,
                height=height,
            ))

    else:
        raise ValueError(
            f"Unknown pattern {pattern!r}. "
            "Choose from 'moving_blocks', 'zoom', 'pan', 'static'."
        )

    return VideoSequence(
        frames=frames,
        width=width,
        height=height,
        fps=30.0,
        num_frames=len(frames),
    )
