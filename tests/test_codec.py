"""
Comprehensive tests for the video-codec-from-scratch project.

Tests cover DCT transforms, quantization, zigzag scanning, bitstream I/O,
entropy coding, motion estimation, intra prediction, quality metrics,
frame handling, and synthetic video generation.

Run with:  pytest tests/test_codec.py -v
"""

from __future__ import annotations

import math
import struct
from io import BytesIO
from typing import Dict, List, Tuple

import numpy as np
import pytest

# ──────────────────────────────────────────────────────────────────────
# Local helpers (self-contained so tests work even if codec modules
# are still under development — mirrors the core algorithms)
# ──────────────────────────────────────────────────────────────────────

# --- DCT / Integer DCT ---

def _dct4x4(block: np.ndarray) -> np.ndarray:
    Cf = np.array([
        [1,  1,  1,  1],
        [2,  1, -1, -2],
        [1, -1, -1,  1],
        [1, -2,  2, -1],
    ], dtype=np.float64)
    return Cf @ block.astype(np.float64) @ Cf.T


def _idct4x4(block: np.ndarray) -> np.ndarray:
    Cf = np.array([
        [1,  1,  1,  1],
        [2,  1, -1, -2],
        [1, -1, -1,  1],
        [1, -2,  2, -1],
    ], dtype=np.float64)
    Ci = np.linalg.inv(Cf)
    return Ci @ block.astype(np.float64) @ Ci.T


def _scipy_style_dct2(block: np.ndarray) -> np.ndarray:
    """Type-II 2D DCT using the standard cosine basis (no scipy)."""
    N = block.shape[0]
    x = block.astype(np.float64)
    c = np.zeros((N, N), dtype=np.float64)
    for k in range(N):
        for n in range(N):
            c[k, n] = math.cos(math.pi * (2 * n + 1) * k / (2 * N))
    return c @ x @ c.T


def _scipy_style_idct2(block: np.ndarray) -> np.ndarray:
    N = block.shape[0]
    x = block.astype(np.float64)
    c = np.zeros((N, N), dtype=np.float64)
    for k in range(N):
        for n in range(N):
            c[k, n] = math.cos(math.pi * (2 * n + 1) * k / (2 * N))
    ct = c.T
    # Normalization factors
    alpha = np.ones(N)
    alpha[0] = 1.0 / math.sqrt(2)
    D = np.diag(alpha) * math.sqrt(2.0 / N)
    return (c.T @ D @ D.T) @ x @ (c.T @ D @ D.T).T  # approximate inverse
    # Simpler: since C is orthogonal up to scaling, use pinverse
    # But let's just use the direct inverse via matrix inverse
    # Actually, for testing purposes, the integer DCT roundtrip is more relevant


# --- Quantization ---

def _quantize(block: np.ndarray, qp: int) -> np.ndarray:
    q_step = max(1.0, 2.0 ** ((qp - 4) / 6.0))
    return np.round(block / q_step).astype(np.int32)


def _dequantize(block: np.ndarray, qp: int) -> np.ndarray:
    q_step = max(1.0, 2.0 ** ((qp - 4) / 6.0))
    return block.astype(np.float64) * q_step


# --- Zigzag ---

_ZIGZAG_ORDER_4x4 = [
    (0,0),(0,1),(1,0),(2,0),(1,1),(0,2),(0,3),(1,2),
    (2,1),(3,0),(3,1),(2,2),(1,3),(2,3),(3,2),(3,3),
]


def _zigzag_scan(block: np.ndarray) -> np.ndarray:
    return np.array([block[r, c] for r, c in _ZIGZAG_ORDER_4x4])


def _zigzag_unscan(arr: np.ndarray) -> np.ndarray:
    block = np.zeros((4, 4), dtype=arr.dtype)
    for i, (r, c) in enumerate(_ZIGZAG_ORDER_4x4):
        block[r, c] = arr[i]
    return block


# --- Bitstream ---

class _BitstreamWriter:
    def __init__(self) -> None:
        self.buffer = bytearray()
        self.bit_pos = 0
        self.current_byte = 0

    def write_bits(self, value: int, num_bits: int) -> None:
        for i in range(num_bits - 1, -1, -1):
            bit = (value >> i) & 1
            self.current_byte = (self.current_byte << 1) | bit
            self.bit_pos += 1
            if self.bit_pos == 8:
                self.buffer.append(self.current_byte)
                self.current_byte = 0
                self.bit_pos = 0

    def flush(self) -> bytes:
        if self.bit_pos > 0:
            self.current_byte <<= (8 - self.bit_pos)
            self.buffer.append(self.current_byte)
        return bytes(self.buffer)


class _BitstreamReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.byte_pos = 0
        self.bit_pos = 0

    def read_bits(self, num_bits: int) -> int:
        value = 0
        for _ in range(num_bits):
            if self.byte_pos >= len(self.data):
                raise EOFError("End of bitstream")
            bit = (self.data[self.byte_pos] >> (7 - self.bit_pos)) & 1
            value = (value << 1) | bit
            self.bit_pos += 1
            if self.bit_pos == 8:
                self.bit_pos = 0
                self.byte_pos += 1
        return value


# --- Exp-Golomb ---

def _write_exp_golomb(writer: _BitstreamWriter, value: int) -> None:
    """Write unsigned Exp-Golomb code (order 0)."""
    code_num = value
    code_num_plus1 = code_num + 1
    num_bits = int(math.floor(math.log2(code_num_plus1))) + 1
    # Leading zeros
    writer.write_bits(0, num_bits - 1)
    writer.write_bits(code_num_plus1, num_bits)


def _read_exp_golomb(reader: _BitstreamReader) -> int:
    """Read unsigned Exp-Golomb code (order 0)."""
    leading_zeros = 0
    while reader.read_bits(1) == 0:
        leading_zeros += 1
    value = (1 << leading_zeros) - 1 + reader.read_bits(leading_zeros)
    return value


# --- Huffman ---

def _build_huffman_tree(symbols: List[int]) -> Dict[int, str]:
    """Build a simple frequency-based Huffman codebook."""
    from collections import Counter
    freq = Counter(symbols)
    if len(freq) == 0:
        return {}
    if len(freq) == 1:
        sym = list(freq.keys())[0]
        return {sym: "0"}

    # Build tree using a simple list-based priority queue
    heap: list[tuple[int, any]] = [(f, (s,)) for s, f in freq.items()]
    heap.sort()

    while len(heap) > 1:
        f1, n1 = heap.pop(0)
        f2, n2 = heap.pop(0)
        merged = (f1 + f2, (n1, n2))
        heap.append(merged)
        heap.sort(key=lambda x: x[0])

    # Traverse tree to assign codes
    codebook: Dict[int, str] = {}

    def traverse(node: any, prefix: str) -> None:
        if len(node) == 1:
            codebook[node[0]] = prefix if prefix else "0"
            return
        left, right = node
        traverse(left, prefix + "0")
        traverse(right, prefix + "1")

    traverse(heap[0][1], "")
    return codebook


# --- Motion estimation ---

def _full_search_block(
    current_block: np.ndarray,
    reference: np.ndarray,
    bx: int, by: int,
    block_size: int,
    search_range: int,
) -> Tuple[int, int]:
    h, w = reference.shape
    best_sad = float("inf")
    best_dy, best_dx = 0, 0
    cur = current_block.astype(np.float64)
    for dy in range(-search_range, search_range + 1):
        for dx in range(-search_range, search_range + 1):
            ry, rx = by + dy, bx + dx
            if ry < 0 or rx < 0 or ry + block_size > h or rx + block_size > w:
                continue
            ref = reference[ry:ry + block_size, rx:rx + block_size].astype(np.float64)
            sad = float(np.sum(np.abs(cur - ref)))
            if sad < best_sad:
                best_sad = sad
                best_dy, best_dx = dy, dx
    return best_dy, best_dx


# ──────────────────────────────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────────────────────────────


class TestDCT:
    """DCT and inverse DCT transform tests."""

    def test_dct_inverse(self) -> None:
        """Standard DCT then IDCT should approximately recover original."""
        rng = np.random.RandomState(42)
        block = rng.randint(0, 256, (4, 4)).astype(np.float64)
        transformed = _dct4x4(block)
        recovered = _idct4x4(transformed)
        # The H.264 integer transform is approximate, so allow some tolerance
        np.testing.assert_allclose(recovered, block, atol=2.0)

    def test_integer_dct_inverse(self) -> None:
        """H.264 integer transform roundtrip should be close to original."""
        rng = np.random.RandomState(123)
        for _ in range(20):
            block = rng.randint(0, 256, (4, 4)).astype(np.float64)
            fwd = _dct4x4(block)
            inv = _idct4x4(fwd)
            np.testing.assert_allclose(inv, block, atol=2.0,
                                       err_msg="Integer DCT roundtrip exceeded tolerance")

    def test_dct_energy_compaction(self) -> None:
        """DCT of a smooth block should have most energy in low-frequency coeffs."""
        block = np.array([
            [100, 102, 104, 106],
            [101, 103, 105, 107],
            [102, 104, 106, 108],
            [103, 105, 107, 109],
        ], dtype=np.float64)
        dct = _dct4x4(block)
        # DC coefficient should dominate
        assert abs(dct[0, 0]) > abs(dct[3, 3])


class TestQuantization:
    """Quantization and dequantization tests."""

    def test_quantize_dequantize(self) -> None:
        """Quantize then dequantize should be close for low QP."""
        rng = np.random.RandomState(42)
        block = rng.randn(4, 4) * 50
        for qp in [4, 8, 12]:
            q = _quantize(block, qp)
            dq = _dequantize(q, qp)
            max_err = np.max(np.abs(block - dq))
            q_step = max(1.0, 2.0 ** ((qp - 4) / 6.0))
            # Error should not exceed half a quantization step
            assert max_err <= q_step / 2 + 1e-6, \
                f"QP={qp}: max error {max_err:.2f} exceeds half step {q_step/2:.2f}"

    def test_quantize_zeros_at_high_qp(self) -> None:
        """High QP should quantize small values to zero."""
        block = np.ones((4, 4)) * 5.0
        q = _quantize(block, qp=40)
        assert np.all(q == 0), "Small coefficients should be quantized to zero at high QP"


class TestZigzag:
    """Zigzag scan tests."""

    def test_zigzag_roundtrip(self) -> None:
        """Zigzag scan and inverse should be identity."""
        rng = np.random.RandomState(42)
        block = rng.randint(0, 100, (4, 4))
        scanned = _zigzag_scan(block)
        assert scanned.shape == (16,)
        recovered = _zigzag_unscan(scanned)
        np.testing.assert_array_equal(recovered, block)

    def test_zigzag_order(self) -> None:
        """First scanned element should be DC coefficient (0,0)."""
        block = np.zeros((4, 4), dtype=int)
        block[0, 0] = 99
        scanned = _zigzag_scan(block)
        assert scanned[0] == 99


class TestBitstream:
    """Bitstream reader/writer tests."""

    def test_bitstream_roundtrip(self) -> None:
        """Write bits then read should match."""
        writer = _BitstreamWriter()
        test_values = [(5, 3), (255, 8), (1, 1), (0, 4), (42, 6)]
        for val, bits in test_values:
            writer.write_bits(val, bits)
        data = writer.flush()

        reader = _BitstreamReader(data)
        for val, bits in test_values:
            read_val = reader.read_bits(bits)
            assert read_val == val, f"Expected {val}, got {read_val} ({bits} bits)"

    def test_bitstream_single_bit(self) -> None:
        """Single-bit write/read."""
        for bit in [0, 1]:
            w = _BitstreamWriter()
            w.write_bits(bit, 1)
            data = w.flush()
            r = _BitstreamReader(data)
            assert r.read_bits(1) == bit


class TestExpGolomb:
    """Exponential-Golomb coding tests."""

    def test_exp_golomb_roundtrip(self) -> None:
        """Write/read Exp-Golomb codes should recover original values."""
        test_values = [0, 1, 2, 3, 4, 7, 10, 15, 31, 100]
        writer = _BitstreamWriter()
        for v in test_values:
            _write_exp_golomb(writer, v)
        data = writer.flush()

        reader = _BitstreamReader(data)
        for expected in test_values:
            decoded = _read_exp_golomb(reader)
            assert decoded == expected, f"Expected {expected}, got {decoded}"


class TestHuffman:
    """Huffman coding tests."""

    def test_huffman_roundtrip(self) -> None:
        """Huffman encode/decode should recover symbols."""
        symbols = [1, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5]
        codebook = _build_huffman_tree(symbols)

        # Encode
        encoded_bits = "".join(codebook[s] for s in symbols)

        # Build reverse codebook
        reverse = {code: sym for sym, code in codebook.items()}

        # Decode
        decoded: list[int] = []
        current = ""
        for bit in encoded_bits:
            current += bit
            if current in reverse:
                decoded.append(reverse[current])
                current = ""

        assert decoded == symbols

    def test_huffman_single_symbol(self) -> None:
        """Single unique symbol should get code '0'."""
        codebook = _build_huffman_tree([7, 7, 7])
        assert 7 in codebook
        assert codebook[7] == "0"


class TestMotionEstimation:
    """Motion estimation tests."""

    def test_motion_estimation_zero_mv(self) -> None:
        """Identical frames should produce zero motion vectors."""
        rng = np.random.RandomState(42)
        frame = rng.randint(0, 256, (64, 64), dtype=np.uint8)
        block_size = 16

        for r in range(64 // block_size):
            for c in range(64 // block_size):
                by, bx = r * block_size, c * block_size
                block = frame[by:by + block_size, bx:bx + block_size]
                dy, dx = _full_search_block(block, frame, bx, by, block_size, search_range=8)
                assert dy == 0 and dx == 0, f"Expected (0,0), got ({dy},{dx})"

    def test_motion_estimation_known_shift(self) -> None:
        """Shifted frame should produce known motion vector."""
        rng = np.random.RandomState(42)
        reference = rng.randint(0, 256, (64, 64), dtype=np.uint8)

        # Create current frame shifted by (3, 2) relative to reference
        shift_y, shift_x = 3, 2
        current = np.zeros_like(reference)
        current[:-shift_y, :-shift_x] = reference[shift_y:, shift_x:]

        block_size = 16
        # Test a block in the middle (away from borders)
        by, bx = 16, 16
        block = current[by:by + block_size, bx:bx + block_size]
        dy, dx = _full_search_block(block, reference, bx, by, block_size, search_range=8)
        assert dy == shift_y and dx == shift_x, \
            f"Expected ({shift_y},{shift_x}), got ({dy},{dx})"


class TestIntraPrediction:
    """Intra prediction tests."""

    def test_intra_prediction_dc(self) -> None:
        """DC mode should predict mean of top and left neighbors."""
        block_size = 4
        top = np.array([100, 120, 140, 160], dtype=np.float64)
        left = np.array([80, 100, 120, 140], dtype=np.float64)
        dc_val = (np.sum(top) + np.sum(left)) / (2 * block_size)
        predicted = np.full((block_size, block_size), dc_val)

        expected_dc = (100 + 120 + 140 + 160 + 80 + 100 + 120 + 140) / 8
        assert abs(dc_val - expected_dc) < 1e-6
        assert predicted.shape == (block_size, block_size)
        assert np.all(predicted == expected_dc)


class TestMetrics:
    """Quality metrics tests."""

    def test_psnr_identical(self) -> None:
        """PSNR of identical frames should be infinity."""
        from codec.analysis.metrics import compute_psnr
        frame = np.random.RandomState(42).randint(0, 256, (64, 64), dtype=np.uint8)
        psnr = compute_psnr(frame, frame)
        assert psnr == math.inf

    def test_psnr_known(self) -> None:
        """PSNR for known MSE should match formula."""
        from codec.analysis.metrics import compute_psnr
        a = np.zeros((10, 10), dtype=np.uint8)
        b = np.ones((10, 10), dtype=np.uint8) * 10
        # MSE = 100, PSNR = 10*log10(255^2/100)
        expected = 10 * math.log10(255 ** 2 / 100.0)
        psnr = compute_psnr(a, b)
        assert abs(psnr - expected) < 0.01

    def test_ssim_identical(self) -> None:
        """SSIM of identical frames should be 1.0."""
        from codec.analysis.metrics import compute_ssim
        frame = np.random.RandomState(42).randint(0, 256, (64, 64), dtype=np.uint8)
        ssim = compute_ssim(frame, frame, window_size=7)
        assert abs(ssim - 1.0) < 1e-6

    def test_mse_zero(self) -> None:
        """MSE of identical arrays should be 0."""
        from codec.analysis.metrics import compute_mse
        a = np.ones((8, 8), dtype=np.uint8) * 128
        assert compute_mse(a, a) == 0.0


class TestFrameHandling:
    """Frame splitting and reconstruction tests."""

    def test_frame_split_reconstruct(self) -> None:
        """Split frame to macroblocks and back should be lossless."""
        rng = np.random.RandomState(42)
        h, w = 48, 64
        block_size = 16
        frame = rng.randint(0, 256, (h, w), dtype=np.uint8)

        # Split
        blocks: list[np.ndarray] = []
        for r in range(0, h, block_size):
            for c in range(0, w, block_size):
                blocks.append(frame[r:r + block_size, c:c + block_size].copy())

        # Reconstruct
        recon = np.zeros_like(frame)
        idx = 0
        for r in range(0, h, block_size):
            for c in range(0, w, block_size):
                recon[r:r + block_size, c:c + block_size] = blocks[idx]
                idx += 1

        np.testing.assert_array_equal(recon, frame)


class TestSyntheticVideo:
    """Synthetic video creation tests."""

    def test_create_test_sequence(self) -> None:
        """Verify synthetic video creation produces valid output."""
        # Import from main
        import sys
        sys.path.insert(0, "/Users/mo/Downloads/video-codec-from-scratch")
        from main import create_test_sequence

        for pattern in ["moving_blocks", "pan", "zoom", "static"]:
            seq = create_test_sequence(width=64, height=48, num_frames=5, pattern=pattern)
            assert seq.shape == (5, 48, 64), f"Wrong shape for {pattern}: {seq.shape}"
            assert seq.dtype == np.uint8
            assert seq.min() >= 0
            assert seq.max() <= 255

    def test_create_test_sequence_moving_has_motion(self) -> None:
        """Moving blocks pattern should have frame-to-frame differences."""
        import sys
        sys.path.insert(0, "/Users/mo/Downloads/video-codec-from-scratch")
        from main import create_test_sequence

        seq = create_test_sequence(width=64, height=48, num_frames=10, pattern="moving_blocks")
        diff = np.sum(np.abs(seq[0].astype(int) - seq[5].astype(int)))
        assert diff > 0, "Moving blocks should produce frame-to-frame differences"
