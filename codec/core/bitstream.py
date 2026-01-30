"""Bitstream reader and writer for entropy-coded video data.

This module provides low-level bit-manipulation primitives used by the
entropy-coding layer of the codec.  Two complementary classes are offered:

* :class:`BitstreamWriter` — accumulates individual bits into a byte buffer.
* :class:`BitstreamReader` — reads individual bits back from a byte buffer.

Both classes support the **Exponential-Golomb** (Exp-Golomb) variable-length
codes used pervasively in H.264/AVC for encoding syntax elements such as
motion-vector differences, coefficient levels, and header fields.

Exp-Golomb coding (order 0)
---------------------------
An unsigned Exp-Golomb code for the non-negative integer *x* is constructed
as follows:

1. Let ``code_num = x + 1``.
2. Write ``floor(log2(code_num))`` leading zero bits.
3. Write ``code_num`` in binary (including the leading 1-bit).

This yields a prefix-free code whose length is ``2 * floor(log2(x+1)) + 1``
bits.  The *signed* variant maps integers to code_nums via:

    code_num = 2 * |x|      if x > 0
    code_num = 2 * |x| - 1  if x < 0
    code_num = 0             if x == 0
"""

from __future__ import annotations

from typing import List


class BitstreamWriter:
    """Accumulates individual bits into a compact byte buffer.

    Bits are written MSB-first within each byte, matching the convention
    used by H.264 NAL-unit byte streams.

    Example
    -------
    >>> w = BitstreamWriter()
    >>> w.write_exp_golomb(0)
    >>> w.write_exp_golomb(5)
    >>> data = w.flush()
    """

    def __init__(self) -> None:
        self._bits: List[int] = []

    # -- Primitive writers ---------------------------------------------------

    def write_bit(self, bit: int) -> None:
        """Append a single bit (0 or 1) to the stream.

        Parameters
        ----------
        bit : int
            Must be 0 or 1.

        Raises
        ------
        ValueError
            If *bit* is not 0 or 1.
        """
        if bit not in (0, 1):
            raise ValueError(f"Bit must be 0 or 1, got {bit}")
        self._bits.append(bit)

    def write_bits(self, value: int, num_bits: int) -> None:
        """Write the lowest *num_bits* bits of *value*, MSB first.

        Parameters
        ----------
        value : int
            Non-negative integer whose binary representation is written.
        num_bits : int
            Number of bits to emit (must be >= 0).
        """
        if num_bits < 0:
            raise ValueError("num_bits must be non-negative")
        if value < 0:
            raise ValueError("value must be non-negative for write_bits")
        for i in range(num_bits - 1, -1, -1):
            self._bits.append((value >> i) & 1)

    def write_unsigned(self, value: int, num_bits: int) -> None:
        """Alias for :meth:`write_bits` — write an unsigned integer.

        Parameters
        ----------
        value : int
            Non-negative integer.
        num_bits : int
            Fixed bit-width.
        """
        self.write_bits(value, num_bits)

    def write_signed(self, value: int, num_bits: int) -> None:
        """Write a signed integer using sign-magnitude representation.

        The first bit is the sign (0 = positive / zero, 1 = negative),
        followed by ``num_bits - 1`` magnitude bits.

        Parameters
        ----------
        value : int
            Signed integer.
        num_bits : int
            Total bit-width including the sign bit (must be >= 1).

        Raises
        ------
        ValueError
            If the magnitude does not fit in ``num_bits - 1`` bits.
        """
        if num_bits < 1:
            raise ValueError("num_bits must be at least 1 for signed values")
        magnitude_bits = num_bits - 1
        mag = abs(value)
        if mag >= (1 << magnitude_bits):
            raise ValueError(
                f"|{value}| = {mag} does not fit in {magnitude_bits} magnitude bits"
            )
        sign_bit = 1 if value < 0 else 0
        self.write_bit(sign_bit)
        self.write_bits(mag, magnitude_bits)

    # -- Exp-Golomb ----------------------------------------------------------

    def write_exp_golomb(self, value: int) -> None:
        """Write an unsigned order-0 Exponential-Golomb code.

        The encoding for non-negative integer *value* is:
            code_num = value + 1
            prefix = floor(log2(code_num)) zero-bits
            suffix = code_num in binary (including the leading 1)

        Parameters
        ----------
        value : int
            Non-negative integer to encode.

        Raises
        ------
        ValueError
            If *value* is negative.
        """
        if value < 0:
            raise ValueError(f"Unsigned Exp-Golomb requires non-negative value, got {value}")
        code_num = value + 1
        # Number of bits needed to represent code_num
        n = code_num.bit_length()  # floor(log2(code_num)) + 1
        leading_zeros = n - 1
        # Write leading zeros
        for _ in range(leading_zeros):
            self._bits.append(0)
        # Write code_num in binary (n bits, MSB first)
        self.write_bits(code_num, n)

    def write_signed_exp_golomb(self, value: int) -> None:
        """Write a signed order-0 Exponential-Golomb code.

        The mapping from signed integer to unsigned code_num is::

            value  ->  code_num
              0    ->     0
             +1    ->     1
             -1    ->     2
             +2    ->     3
             -2    ->     4
              …

        Formally: ``code_num = 2*|value| - (1 if value > 0 else 0)`` for
        non-zero values and ``code_num = 0`` for zero.

        Parameters
        ----------
        value : int
            Signed integer.
        """
        if value > 0:
            code_num = 2 * value - 1
        elif value < 0:
            code_num = 2 * (-value)
        else:
            code_num = 0
        self.write_exp_golomb(code_num)

    # -- Finalisation --------------------------------------------------------

    def flush(self) -> bytes:
        """Pack all accumulated bits into a ``bytes`` object.

        Trailing bits in the final byte (if any) are padded with zeros on
        the right (MSB-aligned), following the RBSP trailing-bits convention.

        Returns
        -------
        bytes
            The serialised bitstream.
        """
        # Pad to a byte boundary
        while len(self._bits) % 8 != 0:
            self._bits.append(0)
        byte_array = bytearray()
        for i in range(0, len(self._bits), 8):
            byte_val = 0
            for j in range(8):
                byte_val = (byte_val << 1) | self._bits[i + j]
            byte_array.append(byte_val)
        return bytes(byte_array)

    def bit_count(self) -> int:
        """Return the number of bits written so far (before padding)."""
        return len(self._bits)


class BitstreamReader:
    """Read individual bits and variable-length codes from a byte buffer.

    Bits are consumed MSB-first within each byte, consistent with
    :class:`BitstreamWriter`.

    Parameters
    ----------
    data : bytes
        The byte buffer produced by a :class:`BitstreamWriter`.

    Example
    -------
    >>> r = BitstreamReader(data)
    >>> val = r.read_exp_golomb()
    """

    def __init__(self, data: bytes) -> None:
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError(f"Expected bytes, got {type(data).__name__}")
        self._bits: List[int] = []
        for byte in data:
            for i in range(7, -1, -1):
                self._bits.append((byte >> i) & 1)
        self._pos: int = 0

    # -- Primitive readers ---------------------------------------------------

    def read_bit(self) -> int:
        """Read and return a single bit (0 or 1).

        Raises
        ------
        EOFError
            If the stream is exhausted.
        """
        if self._pos >= len(self._bits):
            raise EOFError("No more bits to read")
        bit = self._bits[self._pos]
        self._pos += 1
        return bit

    def read_bits(self, n: int) -> int:
        """Read *n* bits and return them as an unsigned integer (MSB first).

        Parameters
        ----------
        n : int
            Number of bits to read (must be >= 0).

        Returns
        -------
        int
            The decoded unsigned value.

        Raises
        ------
        EOFError
            If fewer than *n* bits remain.
        """
        if n < 0:
            raise ValueError("n must be non-negative")
        if n == 0:
            return 0
        if self._pos + n > len(self._bits):
            raise EOFError(f"Requested {n} bits but only {len(self._bits) - self._pos} remain")
        value = 0
        for _ in range(n):
            value = (value << 1) | self._bits[self._pos]
            self._pos += 1
        return value

    def read_unsigned(self, n: int) -> int:
        """Read an *n*-bit unsigned integer.  Alias for :meth:`read_bits`."""
        return self.read_bits(n)

    def read_signed(self, n: int) -> int:
        """Read an *n*-bit sign-magnitude signed integer.

        The first bit is the sign (0 = non-negative, 1 = negative) and the
        remaining ``n - 1`` bits encode the magnitude.

        Parameters
        ----------
        n : int
            Total bit-width (including sign).

        Returns
        -------
        int
            The decoded signed value.
        """
        if n < 1:
            raise ValueError("n must be at least 1")
        sign = self.read_bit()
        mag = self.read_bits(n - 1)
        return -mag if sign else mag

    # -- Exp-Golomb ----------------------------------------------------------

    def read_exp_golomb(self) -> int:
        """Read an unsigned order-0 Exponential-Golomb code.

        Algorithm:
        1. Count leading zero bits until a 1-bit is found.  Let this count
           be *leading_zeros*.
        2. Read the next *leading_zeros* bits as *suffix*.
        3. ``code_num = (1 << leading_zeros) - 1 + suffix``
        4. ``value = code_num`` (identity mapping for unsigned).

        Returns
        -------
        int
            Non-negative decoded value.

        Raises
        ------
        EOFError
            If the stream is exhausted before the code is complete.
        """
        leading_zeros = 0
        while True:
            bit = self.read_bit()
            if bit == 1:
                break
            leading_zeros += 1
        # The 1-bit we just read is the MSB of code_num's binary form.
        suffix = self.read_bits(leading_zeros) if leading_zeros > 0 else 0
        code_num = (1 << leading_zeros) - 1 + suffix
        return code_num

    def read_signed_exp_golomb(self) -> int:
        """Read a signed order-0 Exponential-Golomb code.

        First reads an unsigned code_num via :meth:`read_exp_golomb`, then
        maps it back to a signed value::

            code_num  ->  value
               0      ->    0
               1      ->   +1
               2      ->   -1
               3      ->   +2
               4      ->   -2
               …

        Returns
        -------
        int
            Decoded signed value.
        """
        code_num = self.read_exp_golomb()
        if code_num == 0:
            return 0
        # Odd code_nums -> positive, even -> negative
        magnitude = (code_num + 1) // 2
        return magnitude if (code_num % 2 == 1) else -magnitude

    # -- Status --------------------------------------------------------------

    def bits_remaining(self) -> int:
        """Return the number of unread bits."""
        return max(0, len(self._bits) - self._pos)
