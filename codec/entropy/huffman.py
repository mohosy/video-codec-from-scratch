"""Huffman coding implementation with canonical code support.

Provides a complete Huffman encoder/decoder with canonical codes for compact
codebook storage, suitable for entropy coding of quantized transform coefficients.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Optional


@dataclass(order=False)
class HuffmanNode:
    """A node in the Huffman tree.

    Attributes:
        symbol: The symbol value (leaf nodes only).
        frequency: Cumulative frequency of this subtree.
        left: Left child (represents bit '0').
        right: Right child (represents bit '1').
    """

    symbol: Optional[int]
    frequency: int
    left: Optional["HuffmanNode"] = None
    right: Optional["HuffmanNode"] = None

    # For heapq ordering: compare by frequency, break ties with a counter.
    _order: int = field(default=0, compare=False, repr=False)

    def __lt__(self, other: "HuffmanNode") -> bool:
        if self.frequency != other.frequency:
            return self.frequency < other.frequency
        return self._order < other._order

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HuffmanNode):
            return NotImplemented
        return self.frequency == other.frequency and self._order == other._order

    def is_leaf(self) -> bool:
        """Return True if this node is a leaf (has a symbol)."""
        return self.left is None and self.right is None


class HuffmanTree:
    """Huffman coding tree with canonical code support.

    Builds a Huffman tree from symbol frequencies, generates canonical codes,
    and provides encode/decode operations.

    Example::

        tree = HuffmanTree()
        tree.build({0: 5, 1: 9, 2: 12, 3: 13, 4: 16, 5: 45})
        encoded, codebook = tree.encode([5, 0, 1, 2, 3, 4])
        decoded = tree.decode(encoded, 6, codebook)
    """

    def __init__(self) -> None:
        self._root: Optional[HuffmanNode] = None
        self._codebook: dict[int, str] = {}
        self._symbol_frequencies: dict[int, int] = {}
        self._counter: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(self, symbol_frequencies: dict[int, int]) -> None:
        """Build the Huffman tree from a frequency table.

        Uses a min-heap to greedily merge the two lowest-frequency nodes
        until a single root remains, then derives canonical codes.

        Args:
            symbol_frequencies: Mapping of symbol -> frequency.  All
                frequencies must be positive integers.

        Raises:
            ValueError: If *symbol_frequencies* is empty.
        """
        if not symbol_frequencies:
            raise ValueError("symbol_frequencies must be non-empty")

        self._symbol_frequencies = dict(symbol_frequencies)
        self._counter = 0

        # Handle single-symbol edge case.
        if len(symbol_frequencies) == 1:
            sym = next(iter(symbol_frequencies))
            self._root = HuffmanNode(symbol=sym, frequency=symbol_frequencies[sym])
            self._codebook = {sym: "0"}
            return

        # Build min-heap of leaf nodes.
        heap: list[HuffmanNode] = []
        for sym, freq in symbol_frequencies.items():
            node = HuffmanNode(symbol=sym, frequency=freq, _order=self._counter)
            self._counter += 1
            heapq.heappush(heap, node)

        # Merge until one node remains.
        while len(heap) > 1:
            left = heapq.heappop(heap)
            right = heapq.heappop(heap)
            merged = HuffmanNode(
                symbol=None,
                frequency=left.frequency + right.frequency,
                left=left,
                right=right,
                _order=self._counter,
            )
            self._counter += 1
            heapq.heappush(heap, merged)

        self._root = heap[0]

        # Derive code lengths then build canonical codes.
        lengths: dict[int, int] = {}
        self._compute_lengths(self._root, 0, lengths)
        self._codebook = self._canonical_codebook(lengths)

    def encode(self, symbols: list[int]) -> tuple[bytes, dict[int, str]]:
        """Encode a list of symbols into bytes using the current codebook.

        Args:
            symbols: Integer symbols to encode.

        Returns:
            A tuple of (encoded_bytes, codebook).  The encoded bytes are
            bit-packed in MSB-first order and zero-padded to a byte boundary.

        Raises:
            RuntimeError: If the tree has not been built.
            KeyError: If a symbol is not in the codebook.
        """
        if not self._codebook:
            raise RuntimeError("Tree not built; call build() first")

        bits: list[str] = []
        for sym in symbols:
            if sym not in self._codebook:
                raise KeyError(f"Symbol {sym} not in codebook")
            bits.append(self._codebook[sym])

        bitstring = "".join(bits)
        # Pad to byte boundary.
        pad = (8 - len(bitstring) % 8) % 8
        bitstring += "0" * pad

        encoded = bytearray()
        for i in range(0, len(bitstring), 8):
            encoded.append(int(bitstring[i : i + 8], 2))

        return bytes(encoded), dict(self._codebook)

    def decode(
        self, data: bytes, num_symbols: int, codebook: dict[int, str]
    ) -> list[int]:
        """Decode bytes back to symbols using the provided codebook.

        Args:
            data: Encoded bytes (as returned by :meth:`encode`).
            num_symbols: Number of symbols to decode.
            codebook: The codebook mapping symbol -> binary string.

        Returns:
            List of decoded integer symbols.
        """
        # Build reverse lookup: binary string -> symbol.
        reverse: dict[str, int] = {code: sym for sym, code in codebook.items()}

        # Convert bytes to bit string.
        bitstring = "".join(f"{byte:08b}" for byte in data)

        symbols: list[int] = []
        current = ""
        idx = 0
        while len(symbols) < num_symbols and idx < len(bitstring):
            current += bitstring[idx]
            idx += 1
            if current in reverse:
                symbols.append(reverse[current])
                current = ""

        return symbols

    def get_codebook(self) -> dict[int, str]:
        """Return the current codebook mapping symbol -> binary string.

        Raises:
            RuntimeError: If the tree has not been built.
        """
        if not self._codebook:
            raise RuntimeError("Tree not built; call build() first")
        return dict(self._codebook)

    def get_average_length(self) -> float:
        """Compute the weighted average code length in bits.

        Returns:
            Average bits per symbol, weighted by symbol frequency.

        Raises:
            RuntimeError: If the tree has not been built.
        """
        if not self._codebook:
            raise RuntimeError("Tree not built; call build() first")

        total_freq = sum(self._symbol_frequencies.values())
        if total_freq == 0:
            return 0.0

        weighted = sum(
            len(self._codebook[sym]) * freq
            for sym, freq in self._symbol_frequencies.items()
        )
        return weighted / total_freq

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_lengths(
        self, node: Optional[HuffmanNode], depth: int, lengths: dict[int, int]
    ) -> None:
        """Recursively compute the code length of every leaf symbol."""
        if node is None:
            return
        if node.is_leaf():
            lengths[node.symbol] = max(depth, 1)  # type: ignore[arg-type]
            return
        self._compute_lengths(node.left, depth + 1, lengths)
        self._compute_lengths(node.right, depth + 1, lengths)

    @staticmethod
    def _canonical_codebook(lengths: dict[int, int]) -> dict[int, str]:
        """Build a canonical Huffman codebook from code lengths.

        Canonical codes are constructed by:
        1. Sorting symbols by (length, symbol).
        2. Assigning the first code as 0 (with appropriate length).
        3. Incrementing the code for each subsequent symbol, left-shifting
           when the length increases.

        This ensures compact codebook representation — only the lengths
        need to be stored.

        Args:
            lengths: Mapping of symbol -> code length.

        Returns:
            Mapping of symbol -> canonical binary string.
        """
        sorted_symbols = sorted(lengths.items(), key=lambda x: (x[1], x[0]))
        codebook: dict[int, str] = {}
        code = 0
        prev_len = sorted_symbols[0][1]

        for sym, length in sorted_symbols:
            code <<= (length - prev_len)
            codebook[sym] = format(code, f"0{length}b")
            code += 1
            prev_len = length

        return codebook
