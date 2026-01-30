"""Context-Adaptive Variable Length Coding (CAVLC).

Implements the CAVLC residual block coding scheme from H.264/AVC.
Encodes quantized transform coefficients using context-adaptive VLC
tables for coeff_token, level, total_zeros, and run_before.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

# ======================================================================
# H.264 CAVLC lookup tables (subset)
# ======================================================================

# coeff_token tables indexed by nC range.
# Key: (total_coeffs, trailing_ones) -> list[int] (bit pattern).
# Three table sets selected by the nC parameter:
#   table 0: 0 <= nC < 2
#   table 1: 2 <= nC < 4
#   table 2: 4 <= nC < 8

_COEFF_TOKEN_TABLE_0: dict[tuple[int, int], list[int]] = {
    (0, 0): [1],
    (1, 1): [0, 1],
    (2, 2): [0, 0, 1, 1],
    (1, 0): [0, 0, 0, 1, 1],
    (3, 3): [0, 0, 0, 1, 0, 0],
    (2, 1): [0, 0, 0, 1, 0, 1],
    (3, 2): [0, 0, 0, 0, 1, 0, 0],
    (2, 0): [0, 0, 0, 0, 1, 0, 1],
    (4, 3): [0, 0, 0, 0, 0, 1, 1, 0],
    (3, 1): [0, 0, 0, 0, 0, 1, 1, 1],
    (3, 0): [0, 0, 0, 0, 0, 1, 0, 0],
    (4, 2): [0, 0, 0, 0, 0, 1, 0, 1],
    (4, 1): [0, 0, 0, 0, 0, 0, 1, 1, 0],
    (4, 0): [0, 0, 0, 0, 0, 0, 1, 1, 1],
}

_COEFF_TOKEN_TABLE_1: dict[tuple[int, int], list[int]] = {
    (0, 0): [1, 1],
    (1, 1): [1, 0],
    (2, 2): [0, 1, 1],
    (1, 0): [0, 1, 0, 1],
    (3, 3): [0, 1, 0, 0],
    (2, 1): [0, 0, 1, 1],
    (3, 2): [0, 0, 1, 0, 0],
    (2, 0): [0, 0, 1, 0, 1],
    (4, 3): [0, 0, 0, 1, 1, 0],
    (3, 1): [0, 0, 0, 1, 1, 1],
    (3, 0): [0, 0, 0, 1, 0, 0],
    (4, 2): [0, 0, 0, 1, 0, 1],
    (4, 1): [0, 0, 0, 0, 1, 0],
    (4, 0): [0, 0, 0, 0, 1, 1],
}

_COEFF_TOKEN_TABLE_2: dict[tuple[int, int], list[int]] = {
    (0, 0): [1, 1, 1, 1],
    (1, 1): [1, 1, 1, 0],
    (2, 2): [1, 1, 0, 1],
    (1, 0): [1, 1, 0, 0],
    (3, 3): [1, 0, 1, 1],
    (2, 1): [1, 0, 1, 0],
    (3, 2): [1, 0, 0, 1],
    (2, 0): [1, 0, 0, 0],
    (4, 3): [0, 1, 1, 1],
    (3, 1): [0, 1, 1, 0],
    (3, 0): [0, 1, 0, 1],
    (4, 2): [0, 1, 0, 0],
    (4, 1): [0, 0, 1, 1],
    (4, 0): [0, 0, 1, 0],
}

_COEFF_TOKEN_TABLES = [
    _COEFF_TOKEN_TABLE_0,
    _COEFF_TOKEN_TABLE_1,
    _COEFF_TOKEN_TABLE_2,
]

# total_zeros tables: indexed by total_coeffs (1..4 subset), value -> bits
_TOTAL_ZEROS_TABLE: dict[int, dict[int, list[int]]] = {
    1: {
        0: [1],
        1: [0, 1, 1],
        2: [0, 1, 0],
        3: [0, 0, 1, 1],
        4: [0, 0, 1, 0],
        5: [0, 0, 0, 1, 1],
        6: [0, 0, 0, 1, 0],
        7: [0, 0, 0, 0, 1, 1],
        8: [0, 0, 0, 0, 1, 0],
        9: [0, 0, 0, 0, 0, 1, 1],
        10: [0, 0, 0, 0, 0, 1, 0],
        11: [0, 0, 0, 0, 0, 0, 1, 1],
        12: [0, 0, 0, 0, 0, 0, 1, 0],
        13: [0, 0, 0, 0, 0, 0, 0, 1, 1],
        14: [0, 0, 0, 0, 0, 0, 0, 1, 0],
        15: [0, 0, 0, 0, 0, 0, 0, 0, 1],
    },
    2: {
        0: [1, 1, 1],
        1: [1, 1, 0],
        2: [1, 0, 1],
        3: [1, 0, 0],
        4: [0, 1, 1],
        5: [0, 1, 0],
        6: [0, 0, 1, 1],
        7: [0, 0, 1, 0],
        8: [0, 0, 0, 1, 1],
        9: [0, 0, 0, 1, 0],
        10: [0, 0, 0, 0, 1, 1],
        11: [0, 0, 0, 0, 1, 0],
        12: [0, 0, 0, 0, 0, 1],
        13: [0, 0, 0, 0, 0, 0, 1],
        14: [0, 0, 0, 0, 0, 0, 0],
    },
    3: {
        0: [1, 1, 1, 1],
        1: [1, 1, 1, 0],
        2: [1, 1, 0, 1],
        3: [1, 1, 0, 0],
        4: [1, 0, 1, 1],
        5: [1, 0, 1, 0],
        6: [1, 0, 0, 1],
        7: [1, 0, 0, 0],
        8: [0, 1, 1, 1],
        9: [0, 1, 1, 0],
        10: [0, 1, 0, 1],
        11: [0, 1, 0, 0],
        12: [0, 0, 1, 1],
        13: [0, 0, 1, 0],
    },
    4: {
        0: [1, 1, 1],
        1: [1, 1, 0],
        2: [1, 0, 1],
        3: [1, 0, 0],
        4: [0, 1, 1],
        5: [0, 1, 0],
        6: [0, 0, 1, 1],
        7: [0, 0, 1, 0],
        8: [0, 0, 0, 1, 1],
        9: [0, 0, 0, 1, 0],
        10: [0, 0, 0, 0, 1],
        11: [0, 0, 0, 0, 0],
    },
}

# run_before tables: zeros_left (1..6+) -> run_value -> bits
_RUN_BEFORE_TABLE: dict[int, dict[int, list[int]]] = {
    1: {0: [1], 1: [0]},
    2: {0: [1], 1: [0, 1], 2: [0, 0]},
    3: {0: [1, 1], 1: [1, 0], 2: [0, 1], 3: [0, 0]},
    4: {0: [1, 1], 1: [1, 0], 2: [0, 1], 3: [0, 0, 1], 4: [0, 0, 0]},
    5: {0: [1, 1], 1: [1, 0], 2: [0, 1, 1], 3: [0, 1, 0], 4: [0, 0, 1], 5: [0, 0, 0]},
    6: {0: [1, 1], 1: [0, 0, 0], 2: [0, 0, 1], 3: [0, 1, 1], 4: [0, 1, 0], 5: [1, 0, 1], 6: [1, 0, 0]},
}


# ======================================================================
# CAVLC Encoder
# ======================================================================

class CAVLCEncoder:
    """CAVLC encoder for H.264-style residual block coding.

    Encodes a quantized residual block (in scan order) using
    context-adaptive variable-length codes.
    """

    def encode_residual_block(
        self, coefficients: np.ndarray, num_coeffs: int, nc: int = 0
    ) -> list[int]:
        """Encode a 1-D array of quantized coefficients with CAVLC.

        The encoding procedure follows H.264/AVC:
        1. coeff_token (total non-zero coefficients + trailing ones)
        2. Sign bits of trailing ones (reverse order)
        3. Levels of remaining non-zero coefficients
        4. total_zeros
        5. run_before for each coefficient

        Args:
            coefficients: 1-D NumPy array of quantized integer coefficients
                in zig-zag scan order.
            num_coeffs: Maximum number of coefficients in the block (e.g. 16).
            nc: The nC context parameter (derived from neighbouring blocks).

        Returns:
            Encoded bit list.
        """
        coeffs = coefficients[:num_coeffs].astype(int)
        bits: list[int] = []

        # Collect non-zero coefficients in reverse scan order.
        nonzero_indices = np.nonzero(coeffs)[0]
        if len(nonzero_indices) == 0:
            # All zeros — encode (0, 0) coeff_token.
            bits.extend(self._encode_coeff_token(0, 0, nc))
            return bits

        # Non-zero values in reverse scan order.
        nz_values = coeffs[nonzero_indices][::-1].tolist()
        total_coeffs = len(nz_values)

        # Count trailing ones (up to 3, must be +/-1, from the highest
        # frequency end = start of reversed list).
        trailing_ones = 0
        t1_signs: list[int] = []
        for v in nz_values:
            if abs(v) == 1 and trailing_ones < 3:
                trailing_ones += 1
                t1_signs.append(0 if v == 1 else 1)
            else:
                break

        # 1. coeff_token
        bits.extend(self._encode_coeff_token(total_coeffs, trailing_ones, nc))

        # 2. Trailing one signs (in reverse order, i.e. highest freq first).
        for s in t1_signs:
            bits.append(s)

        # 3. Levels (remaining non-zero coefficients, after trailing ones).
        remaining_levels = nz_values[trailing_ones:]
        suffix_length = 0
        if total_coeffs > 10 and trailing_ones < 3:
            suffix_length = 1
        for i, level in enumerate(remaining_levels):
            bits.extend(self._encode_level(level, suffix_length))
            # Adapt suffix length.
            if abs(level) > (3 << (suffix_length - 1)) if suffix_length > 0 else abs(level) > 0:
                suffix_length = min(suffix_length + 1, 6)

        # 4. total_zeros
        last_nonzero_pos = int(nonzero_indices[-1])
        total_zeros = (last_nonzero_pos + 1) - total_coeffs
        if total_coeffs < num_coeffs:
            bits.extend(self._encode_total_zeros(total_zeros, total_coeffs))

        # 5. run_before for each coefficient.
        # Determine runs between consecutive non-zero coefficients.
        sorted_indices = sorted(nonzero_indices, reverse=True)
        zeros_left = total_zeros
        for i in range(len(sorted_indices) - 1):
            if zeros_left == 0:
                break
            run = int(sorted_indices[i] - sorted_indices[i + 1] - 1)
            bits.extend(self._encode_run_before(run, zeros_left))
            zeros_left -= run

        return bits

    def _encode_coeff_token(
        self, total_coeffs: int, trailing_ones: int, nc: int
    ) -> list[int]:
        """Encode coeff_token using the appropriate VLC table.

        Args:
            total_coeffs: Number of non-zero coefficients (0..16).
            trailing_ones: Number of trailing +/-1 coefficients (0..3).
            nc: Context parameter for table selection.

        Returns:
            Bit list.
        """
        if nc < 2:
            table_idx = 0
        elif nc < 4:
            table_idx = 1
        else:
            table_idx = 2

        table = _COEFF_TOKEN_TABLES[table_idx]
        key = (total_coeffs, trailing_ones)
        if key in table:
            return list(table[key])

        # Fallback: use Exp-Golomb-like encoding for entries not in the
        # subset table.
        return self._fallback_coeff_token(total_coeffs, trailing_ones)

    def _encode_level(self, level: int, suffix_length: int) -> list[int]:
        """Encode a coefficient level using level prefix and suffix.

        Args:
            level: Non-zero coefficient value.
            suffix_length: Current suffix length (0..6).

        Returns:
            Bit list.
        """
        abs_level = abs(level)
        sign = 0 if level > 0 else 1

        # level_code combines magnitude and sign.
        level_code = (abs_level - 1) * 2 + sign

        # Prefix.
        if suffix_length == 0:
            level_prefix = level_code // 2
        else:
            level_prefix = level_code >> suffix_length

        level_prefix = min(level_prefix, 15)

        bits: list[int] = []
        # Unary prefix: level_prefix zeros followed by a 1.
        bits.extend([0] * level_prefix)
        bits.append(1)

        # Suffix.
        if suffix_length > 0:
            suffix_val = level_code % (1 << suffix_length)
            for i in range(suffix_length - 1, -1, -1):
                bits.append((suffix_val >> i) & 1)
        elif level_prefix == 14:
            # 4-bit suffix for prefix == 14.
            suffix_val = level_code - 28
            for i in range(3, -1, -1):
                bits.append((suffix_val >> i) & 1)
        elif level_prefix >= 15:
            # 12-bit suffix for prefix >= 15.
            suffix_val = level_code - 30
            for i in range(11, -1, -1):
                bits.append((suffix_val >> i) & 1)

        return bits

    def _encode_total_zeros(self, total_zeros: int, total_coeffs: int) -> list[int]:
        """Encode total_zeros using the VLC table.

        Args:
            total_zeros: Number of zero-valued coefficients before the last
                non-zero coefficient.
            total_coeffs: Total non-zero coefficients.

        Returns:
            Bit list.
        """
        if total_coeffs in _TOTAL_ZEROS_TABLE:
            table = _TOTAL_ZEROS_TABLE[total_coeffs]
            if total_zeros in table:
                return list(table[total_zeros])

        # Fallback: truncated unary.
        bits: list[int] = [0] * total_zeros + [1]
        return bits

    def _encode_run_before(self, run: int, zeros_left: int) -> list[int]:
        """Encode run_before using the VLC table.

        Args:
            run: Number of zeros before the current non-zero coefficient.
            zeros_left: Number of zeros remaining to be distributed.

        Returns:
            Bit list.
        """
        zl = min(zeros_left, 6)
        if zl in _RUN_BEFORE_TABLE:
            table = _RUN_BEFORE_TABLE[zl]
            if run in table:
                return list(table[run])

        # Fallback for large zeros_left (>6): (zeros_left-1) zeros + 1.
        if run < zeros_left:
            return [0] * run + [1]
        return [0] * run

    @staticmethod
    def _fallback_coeff_token(total_coeffs: int, trailing_ones: int) -> list[int]:
        """Fallback encoding for coeff_token not in the subset table.

        Uses a simple fixed-length code: 5 bits for total_coeffs, 2 bits for
        trailing_ones, preceded by an escape prefix [0,0,0,0,0,0,1].
        """
        prefix = [0, 0, 0, 0, 0, 0, 1]
        tc_bits = [(total_coeffs >> i) & 1 for i in range(4, -1, -1)]
        to_bits = [(trailing_ones >> i) & 1 for i in range(1, -1, -1)]
        return prefix + tc_bits + to_bits


# ======================================================================
# CAVLC Decoder
# ======================================================================

class CAVLCDecoder:
    """CAVLC decoder — reverses :class:`CAVLCEncoder` operations."""

    def decode_residual_block(
        self, bits: list[int], num_coeffs: int, nc: int = 0
    ) -> tuple[np.ndarray, int]:
        """Decode a CAVLC-encoded residual block.

        Args:
            bits: Input bit list.
            num_coeffs: Maximum number of coefficients in the block.
            nc: Context parameter.

        Returns:
            Tuple of (coefficient_array, bits_consumed).
        """
        pos = 0
        coeffs = np.zeros(num_coeffs, dtype=np.int32)

        # 1. Decode coeff_token.
        total_coeffs, trailing_ones, consumed = self._decode_coeff_token(
            bits[pos:], nc
        )
        pos += consumed

        if total_coeffs == 0:
            return coeffs, pos

        # 2. Decode trailing one signs.
        t1_levels: list[int] = []
        for _ in range(trailing_ones):
            sign = bits[pos]
            pos += 1
            t1_levels.append(-1 if sign else 1)

        # 3. Decode levels.
        remaining = total_coeffs - trailing_ones
        suffix_length = 0
        if total_coeffs > 10 and trailing_ones < 3:
            suffix_length = 1

        levels: list[int] = []
        for i in range(remaining):
            level, consumed = self._decode_level(bits[pos:], suffix_length)
            pos += consumed
            levels.append(level)
            if abs(level) > (3 << (suffix_length - 1)) if suffix_length > 0 else abs(level) > 0:
                suffix_length = min(suffix_length + 1, 6)

        # All non-zero values in reverse scan order.
        all_nz = t1_levels + levels

        # 4. Decode total_zeros.
        total_zeros = 0
        if total_coeffs < num_coeffs:
            total_zeros, consumed = self._decode_total_zeros(
                bits[pos:], total_coeffs
            )
            pos += consumed

        # 5. Decode run_before.
        runs: list[int] = []
        zeros_left = total_zeros
        for i in range(total_coeffs - 1):
            if zeros_left == 0:
                runs.append(0)
                continue
            run, consumed = self._decode_run_before(bits[pos:], zeros_left)
            pos += consumed
            runs.append(run)
            zeros_left -= run
        runs.append(zeros_left)  # last coefficient gets remaining zeros

        # Reconstruct coefficient array.
        # all_nz is in reverse scan order; runs correspond to each coeff.
        idx = num_coeffs - 1
        # Place from highest scan position downward — but we stored values
        # from high-freq to low-freq.  We need to place them starting from
        # the last non-zero position.
        total_positions = total_coeffs + total_zeros
        position = total_positions - 1
        for i, val in enumerate(all_nz):
            coeffs[position] = val
            if i < len(runs):
                position -= 1 + runs[i]
            else:
                position -= 1

        return coeffs, pos

    def _decode_coeff_token(
        self, bits: list[int], nc: int
    ) -> tuple[int, int, int]:
        """Decode coeff_token.

        Returns (total_coeffs, trailing_ones, bits_consumed).
        """
        if nc < 2:
            table_idx = 0
        elif nc < 4:
            table_idx = 1
        else:
            table_idx = 2

        table = _COEFF_TOKEN_TABLES[table_idx]
        # Build reverse lookup: try matching prefixes of increasing length.
        reverse: dict[tuple[int, ...], tuple[int, int]] = {}
        for (tc, to), code in table.items():
            reverse[tuple(code)] = (tc, to)

        # Try matching from length 1 upward.
        for length in range(1, min(len(bits) + 1, 20)):
            key = tuple(bits[:length])
            if key in reverse:
                tc, to = reverse[key]
                return tc, to, length

        # Try fallback escape code.
        if len(bits) >= 14 and bits[:7] == [0, 0, 0, 0, 0, 0, 1]:
            tc = 0
            for i in range(5):
                tc = (tc << 1) | bits[7 + i]
            to = (bits[12] << 1) | bits[13]
            return tc, to, 14

        return 0, 0, 1

    def _decode_level(
        self, bits: list[int], suffix_length: int
    ) -> tuple[int, int]:
        """Decode a single level value.

        Returns (level, bits_consumed).
        """
        # Count prefix (number of leading zeros before '1').
        level_prefix = 0
        pos = 0
        while pos < len(bits) and bits[pos] == 0:
            level_prefix += 1
            pos += 1
        pos += 1  # skip the '1'

        # Read suffix.
        level_code: int
        if suffix_length > 0:
            suffix_val = 0
            for _ in range(suffix_length):
                if pos < len(bits):
                    suffix_val = (suffix_val << 1) | bits[pos]
                    pos += 1
            level_code = (level_prefix << suffix_length) + suffix_val
        elif level_prefix == 14:
            suffix_val = 0
            for _ in range(4):
                if pos < len(bits):
                    suffix_val = (suffix_val << 1) | bits[pos]
                    pos += 1
            level_code = 28 + suffix_val
        elif level_prefix >= 15:
            suffix_val = 0
            for _ in range(12):
                if pos < len(bits):
                    suffix_val = (suffix_val << 1) | bits[pos]
                    pos += 1
            level_code = 30 + suffix_val
        else:
            level_code = level_prefix * 2 if suffix_length == 0 else level_prefix

        # Recover sign and magnitude.
        sign = level_code & 1
        abs_level = (level_code >> 1) + 1
        level = -abs_level if sign else abs_level

        return level, pos

    def _decode_total_zeros(
        self, bits: list[int], total_coeffs: int
    ) -> tuple[int, int]:
        """Decode total_zeros.

        Returns (total_zeros, bits_consumed).
        """
        if total_coeffs in _TOTAL_ZEROS_TABLE:
            table = _TOTAL_ZEROS_TABLE[total_coeffs]
            reverse: dict[tuple[int, ...], int] = {
                tuple(code): tz for tz, code in table.items()
            }
            for length in range(1, min(len(bits) + 1, 20)):
                key = tuple(bits[:length])
                if key in reverse:
                    return reverse[key], length

        # Fallback: truncated unary.
        pos = 0
        count = 0
        while pos < len(bits) and bits[pos] == 0:
            count += 1
            pos += 1
        if pos < len(bits):
            pos += 1  # skip terminating 1
        return count, pos

    def _decode_run_before(
        self, bits: list[int], zeros_left: int
    ) -> tuple[int, int]:
        """Decode run_before.

        Returns (run, bits_consumed).
        """
        zl = min(zeros_left, 6)
        if zl in _RUN_BEFORE_TABLE:
            table = _RUN_BEFORE_TABLE[zl]
            reverse: dict[tuple[int, ...], int] = {
                tuple(code): run for run, code in table.items()
            }
            for length in range(1, min(len(bits) + 1, 20)):
                key = tuple(bits[:length])
                if key in reverse:
                    return reverse[key], length

        # Fallback.
        pos = 0
        run = 0
        while pos < len(bits) and bits[pos] == 0:
            run += 1
            pos += 1
        if pos < len(bits):
            pos += 1
        return run, pos
