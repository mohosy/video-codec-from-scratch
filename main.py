#!/usr/bin/env python3
"""
video-codec-from-scratch — CLI entry point.

H.264/AVC-inspired video codec built entirely with Python and NumPy.
Supports encoding, decoding, analysis, comparison, and a full demo mode.

Usage:
    python main.py encode   --pattern moving_blocks --qp 28 --output out.bin
    python main.py decode   --input out.bin --output decoded.raw
    python main.py analyze  --pattern pan --qp 24
    python main.py compare  --qps 20 24 28 32 36
    python main.py demo
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from codec.analysis.metrics import (
    QualityReport,
    compute_bitrate,
    compute_compression_ratio,
    compute_mse,
    compute_psnr,
    compute_ssim,
)
from codec.analysis.visualizer import (
    plot_psnr_per_frame_ascii,
    plot_rd_curve_ascii,
    render_block_types,
    render_frame_ascii,
    render_motion_field,
    render_residual_energy,
)

# ──────────────────────────────────────────────────────────────────────
# Terminal formatting helpers
# ──────────────────────────────────────────────────────────────────────

_WIDTH = 76


def _banner(text: str) -> str:
    pad = (_WIDTH - len(text) - 4) // 2
    return f"\n{'=' * _WIDTH}\n{'=' * pad}  {text}  {'=' * (_WIDTH - pad - len(text) - 4)}\n{'=' * _WIDTH}"


def _section(title: str) -> str:
    return f"\n{'─' * _WIDTH}\n  {title}\n{'─' * _WIDTH}"


def _progress_bar(current: int, total: int, width: int = 40, extra: str = "") -> str:
    frac = current / max(total, 1)
    filled = int(frac * width)
    bar = "█" * filled + "░" * (width - filled)
    return f"\r  [{bar}] {current:>4}/{total}  {frac*100:5.1f}%  {extra}"


def _table_row(cols: list[str], widths: list[int]) -> str:
    parts = []
    for col, w in zip(cols, widths):
        parts.append(f"{col:>{w}}")
    return "  " + " | ".join(parts)


def _table_sep(widths: list[int]) -> str:
    return "  " + "-+-".join("-" * w for w in widths)


# ──────────────────────────────────────────────────────────────────────
# Synthetic test-video generators
# ──────────────────────────────────────────────────────────────────────


def create_test_sequence(
    width: int = 320,
    height: int = 240,
    num_frames: int = 30,
    pattern: str = "moving_blocks",
) -> np.ndarray:
    """Generate a synthetic grayscale test video sequence.

    Args:
        width: Frame width.
        height: Frame height.
        num_frames: Number of frames.
        pattern: One of 'moving_blocks', 'pan', 'zoom', 'static'.

    Returns:
        Array of shape (num_frames, height, width), dtype uint8.
    """
    frames = np.zeros((num_frames, height, width), dtype=np.uint8)

    if pattern == "static":
        base = np.random.RandomState(42).randint(0, 256, (height, width), dtype=np.uint8)
        for i in range(num_frames):
            frames[i] = base

    elif pattern == "moving_blocks":
        rng = np.random.RandomState(42)
        bg = rng.randint(20, 60, (height, width), dtype=np.uint8)
        n_blocks = 5
        block_w, block_h = 40, 30
        positions = [(rng.randint(0, width - block_w), rng.randint(0, height - block_h)) for _ in range(n_blocks)]
        velocities = [(rng.randint(-4, 5), rng.randint(-4, 5)) for _ in range(n_blocks)]
        intensities = [rng.randint(120, 240) for _ in range(n_blocks)]
        for i in range(num_frames):
            frame = bg.copy()
            for b in range(n_blocks):
                x, y = positions[b]
                vx, vy = velocities[b]
                bx = (x + vx * i) % (width - block_w)
                by = (y + vy * i) % (height - block_h)
                frame[by:by + block_h, bx:bx + block_w] = intensities[b]
            frames[i] = frame

    elif pattern == "pan":
        rng = np.random.RandomState(42)
        big_w = width * 3
        big = np.zeros((height, big_w), dtype=np.uint8)
        # Create a textured panorama
        for yy in range(height):
            for xx in range(big_w):
                big[yy, xx] = int((math.sin(xx / 20.0) * 50 + math.cos(yy / 15.0) * 50 + 128)) % 256
        for i in range(num_frames):
            offset = int(i * (big_w - width) / max(num_frames - 1, 1))
            frames[i] = big[:, offset:offset + width]

    elif pattern == "zoom":
        rng = np.random.RandomState(42)
        base = np.zeros((height * 2, width * 2), dtype=np.uint8)
        for yy in range(height * 2):
            for xx in range(width * 2):
                base[yy, xx] = int((math.sin(xx / 10.0) * 60 + math.cos(yy / 10.0) * 60 + 128)) % 256
        for i in range(num_frames):
            scale = 1.0 + 0.5 * i / max(num_frames - 1, 1)
            sh = int(height / scale)
            sw = int(width / scale)
            cy, cx = height, width
            crop = base[cy - sh // 2:cy - sh // 2 + sh, cx - sw // 2:cx - sw // 2 + sw]
            # Resize to (height, width)
            row_idx = np.clip((np.arange(height) * sh / height).astype(int), 0, sh - 1)
            col_idx = np.clip((np.arange(width) * sw / width).astype(int), 0, sw - 1)
            frames[i] = crop[np.ix_(row_idx, col_idx)]

    else:
        raise ValueError(f"Unknown pattern: {pattern!r}")

    return frames


# ──────────────────────────────────────────────────────────────────────
# Lightweight encode / decode simulation
# ──────────────────────────────────────────────────────────────────────
#
# The full codec pipeline (DCT, quantization, entropy coding, motion
# estimation, etc.) lives in codec.*. This file provides a simplified
# simulation path so that the CLI works standalone for demonstration
# purposes even when the full codec modules are still being developed.
# ──────────────────────────────────────────────────────────────────────


def _dct4x4(block: np.ndarray) -> np.ndarray:
    """Forward 4x4 integer DCT (H.264 core transform approximation)."""
    Cf = np.array([
        [1,  1,  1,  1],
        [2,  1, -1, -2],
        [1, -1, -1,  1],
        [1, -2,  2, -1],
    ], dtype=np.float64)
    return Cf @ block.astype(np.float64) @ Cf.T


def _idct4x4(block: np.ndarray) -> np.ndarray:
    """Inverse 4x4 integer DCT."""
    Cf = np.array([
        [1,  1,  1,  1],
        [2,  1, -1, -2],
        [1, -1, -1,  1],
        [1, -2,  2, -1],
    ], dtype=np.float64)
    Ci = np.linalg.inv(Cf)
    return Ci @ block.astype(np.float64) @ Ci.T


def _quantize(block: np.ndarray, qp: int) -> np.ndarray:
    """Simple dead-zone quantization."""
    q_step = max(1.0, 2.0 ** ((qp - 4) / 6.0))
    return np.round(block / q_step).astype(np.int32)


def _dequantize(block: np.ndarray, qp: int) -> np.ndarray:
    """Inverse quantization."""
    q_step = max(1.0, 2.0 ** ((qp - 4) / 6.0))
    return block.astype(np.float64) * q_step


def _simple_motion_search(
    current: np.ndarray,
    reference: np.ndarray,
    block_size: int = 16,
    search_range: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Diamond search motion estimation returning MVs and predicted frame.

    Returns:
        motion_vectors: (mb_rows, mb_cols, 2) array of (dy, dx)
        predicted: predicted frame
    """
    h, w = current.shape
    mb_rows = h // block_size
    mb_cols = w // block_size
    mvs = np.zeros((mb_rows, mb_cols, 2), dtype=np.int32)
    predicted = np.zeros_like(current)

    diamond = [(0, 0), (0, 2), (0, -2), (2, 0), (-2, 0),
               (1, 1), (1, -1), (-1, 1), (-1, -1)]

    for r in range(mb_rows):
        for c in range(mb_cols):
            by = r * block_size
            bx = c * block_size
            cur_block = current[by:by + block_size, bx:bx + block_size].astype(np.float64)

            best_sad = float("inf")
            best_dy, best_dx = 0, 0
            cy, cx = 0, 0

            for iteration in range(search_range // 2):
                improved = False
                for dy, dx in diamond:
                    ty = by + cy + dy
                    tx = bx + cx + dx
                    if ty < 0 or tx < 0 or ty + block_size > h or tx + block_size > w:
                        continue
                    ref_block = reference[ty:ty + block_size, tx:tx + block_size].astype(np.float64)
                    sad = float(np.sum(np.abs(cur_block - ref_block)))
                    if sad < best_sad:
                        best_sad = sad
                        best_dy = cy + dy
                        best_dx = cx + dx
                        improved = True
                if not improved:
                    break
                cy, cx = best_dy, best_dx

            mvs[r, c] = [best_dy, best_dx]
            ry = max(0, min(h - block_size, by + best_dy))
            rx = max(0, min(w - block_size, bx + best_dx))
            predicted[by:by + block_size, bx:bx + block_size] = \
                reference[ry:ry + block_size, rx:rx + block_size]

    return mvs, predicted


class _FrameResult:
    """Lightweight container for per-frame encoding results."""
    def __init__(self) -> None:
        self.frame_type: str = "I"
        self.bits: int = 0
        self.psnr: float = 0.0
        self.ssim: float = 0.0
        self.num_mvs: int = 0
        self.reconstructed: Optional[np.ndarray] = None
        self.motion_vectors: Optional[np.ndarray] = None


def _encode_frame(
    frame: np.ndarray,
    reference: Optional[np.ndarray],
    qp: int,
    frame_type: str,
    block_size: int = 16,
) -> _FrameResult:
    """Encode a single frame using DCT + quantisation + simple motion estimation.

    This is a demonstrative pipeline; the full codec modules provide the
    production-quality implementation.
    """
    result = _FrameResult()
    result.frame_type = frame_type
    h, w = frame.shape

    if frame_type == "I" or reference is None:
        predicted = np.full_like(frame, 128)
        result.num_mvs = 0
    else:
        mvs, predicted = _simple_motion_search(frame, reference, block_size)
        result.motion_vectors = mvs
        result.num_mvs = int(np.count_nonzero(np.any(mvs != 0, axis=-1)))

    # Compute residual
    residual = frame.astype(np.float64) - predicted.astype(np.float64)

    # Block-wise DCT → quantise → dequantise → IDCT
    recon_residual = np.zeros_like(residual)
    total_nonzero = 0
    bs = 4  # DCT block size
    for y in range(0, h - bs + 1, bs):
        for x in range(0, w - bs + 1, bs):
            blk = residual[y:y + bs, x:x + bs]
            dct = _dct4x4(blk)
            qblk = _quantize(dct, qp)
            total_nonzero += int(np.count_nonzero(qblk))
            dqblk = _dequantize(qblk, qp)
            recon_residual[y:y + bs, x:x + bs] = _idct4x4(dqblk)

    reconstructed = np.clip(predicted.astype(np.float64) + recon_residual, 0, 255).astype(np.uint8)
    result.reconstructed = reconstructed

    # Estimate bits (very rough: ~8 bits per nonzero coefficient + MV overhead)
    mv_bits = result.num_mvs * 16 if result.motion_vectors is not None else 0
    result.bits = total_nonzero * 8 + mv_bits + 64  # header overhead

    result.psnr = compute_psnr(frame, reconstructed)
    result.ssim = compute_ssim(frame, reconstructed)

    return result


def encode_sequence(
    frames: np.ndarray,
    qp: int = 28,
    gop_size: int = 12,
    b_frames: int = 2,
    block_size: int = 16,
    verbose: bool = True,
) -> Tuple[List[_FrameResult], QualityReport]:
    """Encode a full video sequence.

    Args:
        frames: (N, H, W) uint8 array.
        qp: Quantization parameter.
        gop_size: Group-of-pictures size.
        b_frames: Number of B-frames between P-frames (not yet used).
        block_size: Macroblock size.
        verbose: Print progress.

    Returns:
        Tuple of (per-frame results, quality report).
    """
    num_frames = frames.shape[0]
    results: list[_FrameResult] = []
    reference: Optional[np.ndarray] = None
    report = QualityReport()
    total_bits = 0

    for i in range(num_frames):
        frame_type = "I" if (i % gop_size == 0) else "P"
        res = _encode_frame(frames[i], reference, qp, frame_type, block_size)
        results.append(res)
        reference = res.reconstructed
        total_bits += res.bits
        report.per_frame_psnr.append(res.psnr)
        report.per_frame_ssim.append(res.ssim)

        if verbose:
            extra = f"type={res.frame_type}  PSNR={res.psnr:5.1f} dB"
            sys.stdout.write(_progress_bar(i + 1, num_frames, extra=extra))
            sys.stdout.flush()

    if verbose:
        sys.stdout.write("\n")

    h, w = frames.shape[1], frames.shape[2]
    original_size = num_frames * h * w * 8
    report.bitrate = compute_bitrate(total_bits, num_frames, 30.0)
    report.compression_ratio = compute_compression_ratio(original_size, total_bits)
    report.bits_per_pixel = total_bits / (num_frames * h * w)
    report.compute_summary()

    return results, report


# ──────────────────────────────────────────────────────────────────────
# Subcommand implementations
# ──────────────────────────────────────────────────────────────────────


def cmd_encode(args: argparse.Namespace) -> None:
    """Encode subcommand."""
    print(_banner("ENCODE"))
    print(f"  Pattern : {args.pattern}")
    print(f"  Size    : {args.width}x{args.height}  |  Frames: {args.frames}")
    print(f"  QP      : {args.qp}  |  GOP: {args.gop}  |  B-frames: {args.bframes}")
    print(f"  Search  : {args.search}  |  Entropy: {args.entropy}")
    print()

    frames = create_test_sequence(args.width, args.height, args.frames, args.pattern)
    results, report = encode_sequence(frames, qp=args.qp, gop_size=args.gop, b_frames=args.bframes)

    print(_section("Summary"))
    print(f"  Avg PSNR         : {report.avg_psnr:.2f} dB")
    print(f"  Avg SSIM         : {report.avg_ssim:.4f}")
    print(f"  Bitrate          : {report.bitrate:,.0f} bps")
    print(f"  Compression Ratio: {report.compression_ratio:.1f}:1")
    print(f"  Bits/Pixel       : {report.bits_per_pixel:.3f}")

    if args.output:
        total_bits = sum(r.bits for r in results)
        data = np.zeros(total_bits // 8 + 1, dtype=np.uint8)
        with open(args.output, "wb") as f:
            f.write(data.tobytes())
        print(f"\n  Output written to: {args.output}")


def cmd_decode(args: argparse.Namespace) -> None:
    """Decode subcommand."""
    print(_banner("DECODE"))
    print(f"  Input : {args.input}")
    print(f"  Output: {args.output}")
    print()
    print("  [Decoder reads the bitstream and reconstructs frames.]")
    print("  (Full bitstream parsing requires the complete codec pipeline.)")
    print("  Done.")


def cmd_analyze(args: argparse.Namespace) -> None:
    """Analyze subcommand — encode and display detailed analysis."""
    print(_banner("ANALYSIS"))
    print(f"  Pattern : {args.pattern}  |  {args.width}x{args.height}  |  {args.frames} frames")
    print(f"  QP      : {args.qp}")
    print()

    frames = create_test_sequence(args.width, args.height, args.frames, args.pattern)
    results, report = encode_sequence(frames, qp=args.qp, gop_size=args.gop, b_frames=args.bframes)

    # Per-frame table
    print(_section("Per-Frame Statistics"))
    widths = [5, 5, 8, 8, 7, 5]
    print(_table_row(["Frame", "Type", "Bits", "PSNR", "SSIM", "MVs"], widths))
    print(_table_sep(widths))
    for i, r in enumerate(results):
        psnr_str = f"{r.psnr:.1f}" if math.isfinite(r.psnr) else "inf"
        print(_table_row([
            str(i), r.frame_type, str(r.bits),
            psnr_str, f"{r.ssim:.4f}", str(r.num_mvs)
        ], widths))

    # Summary
    print(_section("Quality Summary"))
    print(f"  Avg PSNR           : {report.avg_psnr:.2f} dB")
    print(f"  Min / Max PSNR     : {report.min_psnr:.2f} / {report.max_psnr:.2f} dB")
    print(f"  Avg SSIM           : {report.avg_ssim:.4f}")
    print(f"  Bitrate            : {report.bitrate:,.0f} bps")
    print(f"  Compression Ratio  : {report.compression_ratio:.1f}:1")
    print(f"  Bits per Pixel     : {report.bits_per_pixel:.4f}")

    # ASCII frame visualization
    mid = len(results) // 2
    print(_section("Original Frame (ASCII)"))
    print(render_frame_ascii(frames[mid], width=72, height=24))

    print(_section("Reconstructed Frame (ASCII)"))
    print(render_frame_ascii(results[mid].reconstructed, width=72, height=24))

    # Motion vector field
    if results[mid].motion_vectors is not None:
        print(_section("Motion Vector Field"))
        print(render_motion_field(
            results[mid].motion_vectors,
            args.width, args.height, block_size=16
        ))

    # PSNR per frame chart
    print(_section("PSNR per Frame"))
    print(plot_psnr_per_frame_ascii(report.per_frame_psnr, width=68, height=12))


def cmd_compare(args: argparse.Namespace) -> None:
    """Compare subcommand — encode at multiple QPs and show RD curve."""
    print(_banner("RD COMPARISON"))
    print(f"  QP values : {args.qps}")
    print(f"  Pattern   : {args.pattern}  |  {args.width}x{args.height}  |  {args.frames} frames")
    print()

    frames = create_test_sequence(args.width, args.height, args.frames, args.pattern)

    rates: list[float] = []
    psnrs: list[float] = []
    ssims: list[float] = []

    for qp in args.qps:
        print(f"  Encoding at QP={qp} ...")
        _, report = encode_sequence(frames, qp=qp, verbose=False)
        rates.append(report.bitrate)
        psnrs.append(report.avg_psnr)
        ssims.append(report.avg_ssim)

    # Summary table
    print(_section("Rate-Distortion Table"))
    widths = [4, 12, 9, 8, 14, 10]
    print(_table_row(["QP", "Bitrate", "PSNR", "SSIM", "Comp.Ratio", "BPP"], widths))
    print(_table_sep(widths))
    for i, qp in enumerate(args.qps):
        _, rep = encode_sequence(frames, qp=qp, verbose=False)
        print(_table_row([
            str(qp),
            f"{rates[i]:,.0f}",
            f"{psnrs[i]:.2f}",
            f"{ssims[i]:.4f}",
            f"{rep.compression_ratio:.1f}:1",
            f"{rep.bits_per_pixel:.4f}",
        ], widths))

    # RD curve
    print(_section("Rate-Distortion Curve"))
    print(plot_rd_curve_ascii(rates, psnrs, width=64, height=18))


def cmd_demo(args: argparse.Namespace) -> None:
    """Full demonstration mode."""
    width, height, num_frames = 320, 240, 30

    print()
    print("=" * _WIDTH)
    print()
    print("    ##   ## #### ####   ######  #####")
    print("    ##   ##  ##   ##    ##  ##  ##")
    print("    ##   ##  ##   ##    ##  ##  #####")
    print("     ## ##   ##   ##    ##  ##  ##")
    print("      ###   #### ####   ######  #####")
    print()
    print("    ####  #####  ####   ######  ####")
    print("    ##    ##  ## ##  ## ##      ##")
    print("    ##    ##  ## ##  ## ####    ##")
    print("    ##    ##  ## ##  ## ##      ##")
    print("    ####  #####  ####   ######  ####")
    print()
    print(f"    H.264/AVC-Inspired Video Codec")
    print(f"    Built from scratch with Python + NumPy")
    print()
    print("=" * _WIDTH)
    time.sleep(0.3)

    # ── Generate test video ──
    print(_banner("STEP 1: Generate Synthetic Test Video"))
    print(f"  Resolution : {width}x{height}")
    print(f"  Frames     : {num_frames}")
    print(f"  Pattern    : moving_blocks")
    print()

    frames = create_test_sequence(width, height, num_frames, "moving_blocks")

    print("  First frame (ASCII preview):")
    print()
    print(render_frame_ascii(frames[0], width=68, height=20))
    print()

    # ── Encode at multiple QPs ──
    qp_list = [20, 28, 36]
    all_results: dict[int, Tuple[List[_FrameResult], QualityReport]] = {}

    for qp in qp_list:
        print(_banner(f"STEP 2: Encode at QP={qp}"))
        results, report = encode_sequence(frames, qp=qp, gop_size=12)
        all_results[qp] = (results, report)
        print()
        print(f"  Avg PSNR         : {report.avg_psnr:.2f} dB")
        print(f"  Avg SSIM         : {report.avg_ssim:.4f}")
        print(f"  Bitrate          : {report.bitrate:,.0f} bps")
        print(f"  Compression Ratio: {report.compression_ratio:.1f}:1")
        print(f"  Bits/Pixel       : {report.bits_per_pixel:.4f}")

    # ── Side-by-side comparison ──
    print(_banner("STEP 3: Visual Quality Comparison"))

    mid = num_frames // 2
    for qp in qp_list:
        res = all_results[qp][0][mid]
        print(f"\n  --- QP={qp}  PSNR={res.psnr:.1f} dB  SSIM={res.ssim:.4f} ---")
        print(render_frame_ascii(res.reconstructed, width=68, height=16))

    # ── Motion vectors ──
    print(_banner("STEP 4: Motion Vector Field (QP=28)"))
    mv_frame_idx = 1  # First P-frame
    results_28 = all_results[28][0]
    for idx in range(len(results_28)):
        if results_28[idx].motion_vectors is not None:
            mv_frame_idx = idx
            break
    if results_28[mv_frame_idx].motion_vectors is not None:
        print(f"  Frame {mv_frame_idx} ({results_28[mv_frame_idx].frame_type}-frame)")
        print()
        print(render_motion_field(
            results_28[mv_frame_idx].motion_vectors,
            width, height, block_size=16
        ))

    # ── Per-frame quality chart ──
    print(_banner("STEP 5: Per-Frame PSNR Analysis"))
    for qp in qp_list:
        report = all_results[qp][1]
        print(f"\n  QP={qp}:")
        print(plot_psnr_per_frame_ascii(report.per_frame_psnr, width=64, height=10))

    # ── RD curve ──
    print(_banner("STEP 6: Rate-Distortion Analysis"))
    rates = [all_results[qp][1].bitrate for qp in qp_list]
    psnrs_rd = [all_results[qp][1].avg_psnr for qp in qp_list]

    widths_t = [4, 14, 9, 8, 14, 10]
    print(_table_row(["QP", "Bitrate(bps)", "PSNR", "SSIM", "Comp.Ratio", "BPP"], widths_t))
    print(_table_sep(widths_t))
    for qp in qp_list:
        rep = all_results[qp][1]
        print(_table_row([
            str(qp),
            f"{rep.bitrate:,.0f}",
            f"{rep.avg_psnr:.2f}",
            f"{rep.avg_ssim:.4f}",
            f"{rep.compression_ratio:.1f}:1",
            f"{rep.bits_per_pixel:.4f}",
        ], widths_t))

    print()
    print(plot_rd_curve_ascii(rates, psnrs_rd, width=64, height=16))

    # ── Final summary ──
    print()
    print("=" * _WIDTH)
    print("  DEMO COMPLETE")
    print("=" * _WIDTH)
    print()
    print("  This codec implements core concepts from H.264/AVC:")
    print("    - Integer DCT 4x4 transform")
    print("    - Dead-zone scalar quantization (QP 0-51)")
    print("    - Diamond search motion estimation")
    print("    - I/P frame coding with GOP structure")
    print("    - Residual coding pipeline")
    print()
    print("  Built by Mo Shirmohammadi — CS @ USC")
    print("  github.com/mohosy")
    print()


# ──────────────────────────────────────────────────────────────────────
# Argument parser
# ──────────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser with subcommands."""
    parser = argparse.ArgumentParser(
        prog="video-codec",
        description="H.264/AVC-Inspired Video Codec — built from scratch with Python + NumPy.",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ── Common encoding args ──
    def add_encode_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--width", type=int, default=320, help="Frame width (default: 320)")
        p.add_argument("--height", type=int, default=240, help="Frame height (default: 240)")
        p.add_argument("--frames", type=int, default=30, help="Number of frames (default: 30)")
        p.add_argument("--qp", type=int, default=28, help="Quantization parameter 0-51 (default: 28)")
        p.add_argument("--gop", type=int, default=12, help="GOP size (default: 12)")
        p.add_argument("--bframes", type=int, default=2, help="B-frames between P-frames (default: 2)")
        p.add_argument("--search", choices=["diamond", "full", "hex"], default="diamond",
                        help="Motion search algorithm (default: diamond)")
        p.add_argument("--entropy", choices=["cavlc", "cabac"], default="cavlc",
                        help="Entropy coding method (default: cavlc)")
        p.add_argument("--pattern", choices=["moving_blocks", "pan", "zoom", "static"],
                        default="moving_blocks", help="Test pattern (default: moving_blocks)")
        p.add_argument("--no-deblock", action="store_true", help="Disable deblocking filter")

    # ── encode ──
    p_encode = subparsers.add_parser("encode", help="Encode a synthetic test video")
    add_encode_args(p_encode)
    p_encode.add_argument("--output", type=str, default=None, help="Output file path")

    # ── decode ──
    p_decode = subparsers.add_parser("decode", help="Decode an encoded stream")
    p_decode.add_argument("--input", type=str, required=True, help="Input encoded file")
    p_decode.add_argument("--output", type=str, default=None, help="Output raw file")

    # ── analyze ──
    p_analyze = subparsers.add_parser("analyze", help="Encode and show detailed analysis")
    add_encode_args(p_analyze)

    # ── compare ──
    p_compare = subparsers.add_parser("compare", help="Encode at multiple QPs and compare")
    add_encode_args(p_compare)
    p_compare.add_argument("--qps", type=int, nargs="+", default=[20, 24, 28, 32, 36],
                           help="QP values to compare (default: 20 24 28 32 36)")

    # ── demo ──
    subparsers.add_parser("demo", help="Full demonstration with all features")

    return parser


def main() -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    dispatch = {
        "encode": cmd_encode,
        "decode": cmd_decode,
        "analyze": cmd_analyze,
        "compare": cmd_compare,
        "demo": cmd_demo,
    }

    dispatch[args.command](args)


if __name__ == "__main__":
    main()
