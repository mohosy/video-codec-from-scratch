"""Context-Adaptive Binary Arithmetic Coding (simplified).

Implements a simplified CABAC engine inspired by H.264/AVC with:
- Binary arithmetic coding with context-adaptive probability modeling
- Bypass mode for equiprobable bins
- Terminate mode for end-of-slice signaling
- A 64-state probability model with LPS/MPS transitions
- Exp-Golomb coding as a simpler entropy coding alternative
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Simplified 64-state probability table (LPS probability in Q15 fixed-point)
# ---------------------------------------------------------------------------
# Each state stores: (lps_probability_q15, next_state_mps, next_state_lps)
# Probabilities decrease (approach certainty) as state index increases.

_NUM_STATES = 64

def _build_probability_table() -> list[tuple[int, int, int]]:
    """Build a simplified 64-state LPS probability transition table.

    Returns a list of (p_lps_q15, next_mps, next_lps) tuples where
    p_lps_q15 is the LPS probability scaled to [0, 32768].
    """
    table: list[tuple[int, int, int]] = []
    for i in range(_NUM_STATES):
        # Probability decreases exponentially with state index.
        p = int(32768 * (0.5 ** ((i + 1) / 10.0)))
        p = max(p, 1)
        next_mps = min(i + 1, _NUM_STATES - 1)
        next_lps = max(i - 1, 0)
        table.append((p, next_mps, next_lps))
    return table


_PROB_TABLE: list[tuple[int, int, int]] = _build_probability_table()


# ---------------------------------------------------------------------------
# Context Model
# ---------------------------------------------------------------------------

class ContextModel:
    """Maintains per-context probability estimates with LPS/MPS transitions.

    Each context has a state index into the probability table and a most
    probable symbol (MPS) value.

    Attributes:
        num_contexts: Number of independent context models.
    """

    def __init__(self, num_contexts: int = 460) -> None:
        self.num_contexts = num_contexts
        # Initial state: roughly equi-probable (state 0 ≈ 0.5).
        self._state: list[int] = [0] * num_contexts
        self._mps: list[int] = [0] * num_contexts

    def get_state(self, ctx: int) -> tuple[int, int, int]:
        """Return (p_lps_q15, state_idx, mps) for context *ctx*."""
        s = self._state[ctx]
        p_lps, _, _ = _PROB_TABLE[s]
        return p_lps, s, self._mps[ctx]

    def update(self, ctx: int, bin_value: int) -> None:
        """Update the context model after observing *bin_value*.

        If *bin_value* equals the MPS, transition toward higher certainty;
        otherwise transition toward lower certainty and potentially swap MPS.
        """
        s = self._state[ctx]
        _, next_mps, next_lps = _PROB_TABLE[s]

        if bin_value == self._mps[ctx]:
            self._state[ctx] = next_mps
        else:
            if s == 0:
                # Swap MPS at equi-probable state.
                self._mps[ctx] = 1 - self._mps[ctx]
            self._state[ctx] = next_lps


# ---------------------------------------------------------------------------
# Arithmetic coder state
# ---------------------------------------------------------------------------

@dataclass
class ArithmeticState:
    """Internal state of the arithmetic coder.

    Uses 16-bit precision for the coding interval [low, low + range).
    """

    low: int = 0
    range: int = 0x1FE  # 510 — initial range
    bits_outstanding: int = 0
    first_bit_flag: bool = True


# ---------------------------------------------------------------------------
# CABAC Encoder
# ---------------------------------------------------------------------------

class CABACEncoder:
    """Simplified CABAC encoder.

    Encodes binary decisions (bins) using context-adaptive arithmetic coding
    with a 64-state probability model.

    Example::

        enc = CABACEncoder()
        enc.encode_bin(1, ctx_idx=0)
        enc.encode_bin(0, ctx_idx=0)
        enc.encode_terminate(1)
        data = enc.finish()
    """

    _RANGE_LPS_TABLE: list[list[int]] = []

    def __init__(self, num_contexts: int = 460) -> None:
        self._ctx = ContextModel(num_contexts)
        self._state = ArithmeticState()
        self._buffer: list[int] = []
        self._output: bytearray = bytearray()
        self._bits_coded: int = 0
        # Pre-build range-LPS lookup (simplified).
        if not CABACEncoder._RANGE_LPS_TABLE:
            CABACEncoder._RANGE_LPS_TABLE = self._build_range_lps()

    # ------------------------------------------------------------------
    # Public encoding methods
    # ------------------------------------------------------------------

    def encode_bin(self, bin_value: int, context_idx: int) -> None:
        """Encode one binary decision using context *context_idx*."""
        p_lps, _, mps = self._ctx.get_state(context_idx)

        r = self._state.range
        # Derive range for LPS from probability.
        range_lps = max((r * p_lps) >> 15, 2)
        range_mps = r - range_lps

        if bin_value != mps:
            # LPS path.
            self._state.low += range_mps
            self._state.range = range_lps
        else:
            # MPS path.
            self._state.range = range_mps

        self._ctx.update(context_idx, bin_value)
        self._renorm()
        self._bits_coded += 1

    def encode_bypass(self, bin_value: int) -> None:
        """Encode one bin in bypass mode (equiprobable)."""
        self._state.low <<= 1
        if bin_value:
            self._state.low += self._state.range

        if self._state.low >= 0x400:
            self._put_bit(1)
            self._state.low -= 0x400
        elif self._state.low < 0x200:
            self._put_bit(0)
        else:
            self._state.low -= 0x200
            self._state.bits_outstanding += 1

        self._bits_coded += 1

    def encode_terminate(self, bin_value: int) -> None:
        """Encode a terminating bin (end of slice)."""
        self._state.range -= 2
        if bin_value:
            self._state.low += self._state.range
            self._state.range = 2
            self._renorm()
            # Flush remaining bits.
            self._put_bit((self._state.low >> 9) & 1)
            self._put_bit_outstanding(((self._state.low >> 8) & 1) ^ 1)
            # Byte-align.
            if len(self._buffer) % 8 != 0:
                pad = 8 - len(self._buffer) % 8
                self._buffer.extend([1] * pad)
        else:
            self._renorm()
        self._bits_coded += 1

    def finish(self) -> bytes:
        """Flush and return encoded bytes."""
        # Pack bit buffer into bytes.
        out = bytearray()
        for i in range(0, len(self._buffer), 8):
            byte = 0
            for j in range(8):
                if i + j < len(self._buffer):
                    byte = (byte << 1) | self._buffer[i + j]
                else:
                    byte <<= 1
            out.append(byte)
        return bytes(out)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _renorm(self) -> None:
        """Renormalize the arithmetic coder interval."""
        while self._state.range < 0x100:
            if self._state.low >= 0x200:
                self._put_bit(1)
                self._state.low -= 0x200
            elif self._state.low < 0x100:
                self._put_bit(0)
            else:
                self._state.low -= 0x100
                self._state.bits_outstanding += 1

            self._state.range <<= 1
            self._state.low <<= 1

    def _put_bit(self, bit: int) -> None:
        """Output a bit followed by outstanding opposite bits."""
        self._buffer.append(bit)
        self._put_bit_outstanding(1 - bit)

    def _put_bit_outstanding(self, bit: int) -> None:
        """Output the outstanding bits."""
        while self._state.bits_outstanding > 0:
            self._buffer.append(bit)
            self._state.bits_outstanding -= 1

    @staticmethod
    def _build_range_lps() -> list[list[int]]:
        """Build a simplified range-LPS table."""
        table: list[list[int]] = []
        for state_idx in range(_NUM_STATES):
            row: list[int] = []
            p_lps, _, _ = _PROB_TABLE[state_idx]
            for q_range_idx in range(4):
                base_range = 0x100 + q_range_idx * 0x40
                rlps = max((base_range * p_lps) >> 15, 2)
                row.append(rlps)
            table.append(row)
        return table


# ---------------------------------------------------------------------------
# CABAC Decoder
# ---------------------------------------------------------------------------

class CABACDecoder:
    """Simplified CABAC decoder.

    Decodes binary decisions from bytes produced by :class:`CABACEncoder`.
    """

    def __init__(self, data: bytes, num_contexts: int = 460) -> None:
        self._ctx = ContextModel(num_contexts)
        self._bits = "".join(f"{b:08b}" for b in data)
        self._pos: int = 0
        self._range: int = 0x1FE
        self._value: int = 0

        # Bootstrap: read initial bits into value register.
        for _ in range(9):
            self._value = (self._value << 1) | self._read_bit()

    # ------------------------------------------------------------------
    # Public decoding methods
    # ------------------------------------------------------------------

    def decode_bin(self, context_idx: int) -> int:
        """Decode one binary decision using context *context_idx*."""
        p_lps, _, mps = self._ctx.get_state(context_idx)

        range_lps = max((self._range * p_lps) >> 15, 2)
        range_mps = self._range - range_lps

        if self._value >= range_mps:
            # LPS.
            bin_val = 1 - mps
            self._value -= range_mps
            self._range = range_lps
        else:
            # MPS.
            bin_val = mps
            self._range = range_mps

        self._ctx.update(context_idx, bin_val)
        self._renorm_d()
        return bin_val

    def decode_bypass(self) -> int:
        """Decode one equiprobable bin."""
        self._value = (self._value << 1) | self._read_bit()
        if self._value >= self._range:
            self._value -= self._range
            return 1
        return 0

    def decode_terminate(self) -> int:
        """Decode a terminating bin."""
        self._range -= 2
        if self._value >= self._range:
            return 1
        self._renorm_d()
        return 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _read_bit(self) -> int:
        if self._pos < len(self._bits):
            bit = int(self._bits[self._pos])
            self._pos += 1
            return bit
        return 0

    def _renorm_d(self) -> None:
        while self._range < 0x100:
            self._range <<= 1
            self._value = (self._value << 1) | self._read_bit()


# ---------------------------------------------------------------------------
# Exp-Golomb Coder
# ---------------------------------------------------------------------------

class ExpGolombCoder:
    """Exponential-Golomb (order 0) encoder/decoder.

    A simpler alternative to CABAC that maps non-negative integers to
    variable-length binary codes.  Used for coding syntax elements such
    as motion vector differences and coefficient levels.
    """

    @staticmethod
    def encode_unsigned(value: int) -> list[int]:
        """Encode a non-negative integer with Exp-Golomb order 0.

        The code for *value* is::

            0...0  1  suffix
            <- M ->    <- M ->

        where M = floor(log2(value + 1)).

        Args:
            value: Non-negative integer to encode.

        Returns:
            List of bits (ints 0/1).
        """
        if value < 0:
            raise ValueError("value must be non-negative")
        code_num = value + 1
        binary = bin(code_num)[2:]  # without '0b'
        m = len(binary) - 1
        bits: list[int] = [0] * m + [int(b) for b in binary]
        return bits

    @staticmethod
    def encode_signed(value: int) -> list[int]:
        """Encode a signed integer with signed Exp-Golomb.

        Maps signed values to unsigned via interleaving:
        0 -> 0, 1 -> 1, -1 -> 2, 2 -> 3, -2 -> 4, ...

        Args:
            value: Signed integer.

        Returns:
            List of bits.
        """
        if value > 0:
            mapped = 2 * value - 1
        elif value < 0:
            mapped = -2 * value
        else:
            mapped = 0
        return ExpGolombCoder.encode_unsigned(mapped)

    @staticmethod
    def decode_unsigned(bits: list[int]) -> tuple[int, int]:
        """Decode an unsigned Exp-Golomb code from a bit list.

        Args:
            bits: List of bits (0/1).

        Returns:
            Tuple of (decoded_value, bits_consumed).
        """
        # Count leading zeros.
        m = 0
        pos = 0
        while pos < len(bits) and bits[pos] == 0:
            m += 1
            pos += 1
        # Read (m+1) bits for the info part (including the leading 1).
        code_num = 0
        for i in range(m + 1):
            if pos < len(bits):
                code_num = (code_num << 1) | bits[pos]
                pos += 1
        return code_num - 1, pos

    @staticmethod
    def decode_signed(bits: list[int]) -> tuple[int, int]:
        """Decode a signed Exp-Golomb code from a bit list.

        Args:
            bits: List of bits.

        Returns:
            Tuple of (decoded_value, bits_consumed).
        """
        unsigned, consumed = ExpGolombCoder.decode_unsigned(bits)
        if unsigned == 0:
            return 0, consumed
        if unsigned % 2 == 1:
            return (unsigned + 1) // 2, consumed
        return -(unsigned // 2), consumed
