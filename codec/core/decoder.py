"""Main video decoder — reconstructs video from an encoded bitstream.

This module reverses the encoding pipeline:

1. Parse the bitstream to extract per-frame and per-macroblock data.
2. For each macroblock: inverse entropy coding, dequantization, inverse
   transform, add prediction, clip.
3. Assemble macroblocks into a full frame and apply the deblocking filter.
4. Store decoded reference frames for subsequent inter-predicted frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from codec.core.bitstream import BitstreamReader
from codec.core.encoder import (
    EncodedFrame,
    EncodedMacroBlock,
    EncodedStream,
    EncoderConfig,
    _dequantize,
    _deblock_frame,
    _intra_predict_dc,
    _intra_predict_horizontal,
    _intra_predict_vertical,
    _zigzag_order,
)
from codec.core.frame import (
    Block,
    Frame,
    FrameBuffer,
    FrameType,
    MacroBlock,
    VideoSequence,
)
from codec.entropy.cabac import ExpGolombCoder
from codec.transform.dct import idct_2d


# ======================================================================
# Video Decoder
# ======================================================================

class VideoDecoder:
    """Main video decoder — converts an :class:`EncodedStream` back to a
    :class:`VideoSequence`.

    The decoder supports two input modes:

    1. **Structured mode** — when the :class:`EncodedStream` contains
       pre-parsed ``encoded_frames`` (fast, used for round-trip testing).
    2. **Bitstream mode** — when only raw ``encoded_data`` bytes are
       available, the decoder parses the bitstream from scratch.

    Args:
        config: Optional encoder config override.  When ``None``, the
            config embedded in the stream is used.
    """

    def __init__(self, config: Optional[EncoderConfig] = None) -> None:
        self._config = config
        self._frame_buffer = FrameBuffer(max_size=5)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def decode(self, stream: EncodedStream) -> VideoSequence:
        """Decode an encoded stream back to a video sequence.

        Args:
            stream: The encoded stream produced by :class:`VideoEncoder`.

        Returns:
            Reconstructed :class:`VideoSequence`.
        """
        config = stream.config or self._config or EncoderConfig()
        self._frame_buffer = FrameBuffer(max_size=5)

        if stream.encoded_frames:
            return self._decode_from_encoded_frames(stream.encoded_frames, config)

        return self._decode_from_bitstream(stream.encoded_data, config)

    def decode_frame(
        self,
        enc_frame: EncodedFrame,
        frame_buffer: FrameBuffer,
        config: EncoderConfig,
    ) -> Frame:
        """Decode a single encoded frame.

        Args:
            enc_frame: Encoded frame data.
            frame_buffer: Reference frame buffer.
            config: Encoder configuration.

        Returns:
            Decoded :class:`Frame`.
        """
        block_size = config.block_size
        width = config.width
        height = config.height

        # Padded dimensions.
        pad_w = ((width + block_size - 1) // block_size) * block_size
        pad_h = ((height + block_size - 1) // block_size) * block_size

        reconstructed = np.zeros((pad_h, pad_w), dtype=np.float64)

        ref_prev = frame_buffer.get_previous()

        mb_cols = pad_w // block_size
        eg = ExpGolombCoder()

        for mb_idx, emb in enumerate(enc_frame.encoded_mbs):
            bx = (mb_idx % mb_cols) * block_size
            by = (mb_idx // mb_cols) * block_size

            decoded_mb = self.decode_macroblock(
                emb, ref_prev, bx, by, block_size, reconstructed, eg,
            )

        # Clip to original dimensions.
        recon = np.clip(reconstructed[:height, :width], 0, 255).astype(np.uint8)

        # Deblocking.
        if config.deblocking:
            recon = _deblock_frame(recon, block_size)

        return Frame(
            pixels=recon,
            frame_type=enc_frame.frame_type,
            index=enc_frame.frame_index,
            width=width,
            height=height,
            is_reference=True,
        )

    def decode_macroblock(
        self,
        emb: EncodedMacroBlock,
        ref_prev: Optional[Frame],
        bx: int,
        by: int,
        block_size: int,
        reconstructed: np.ndarray,
        eg: ExpGolombCoder,
    ) -> np.ndarray:
        """Decode a single macroblock.

        1. Inverse entropy coding (Exp-Golomb) to recover quantized coefficients.
        2. Dequantize.
        3. Inverse DCT to get reconstructed residual.
        4. Add prediction.
        5. Clip and write into the reconstructed frame.

        Args:
            emb: Encoded macroblock data.
            ref_prev: Previous reference frame (or None).
            bx, by: Block position in pixels.
            block_size: Block dimension.
            reconstructed: Partially-reconstructed frame (written in-place).
            eg: ExpGolombCoder instance.

        Returns:
            Reconstructed block (block_size x block_size) as float64.
        """
        # 1. Inverse entropy coding — decode quantized zig-zag coefficients.
        bits = list(emb.bits)
        num_coeffs = block_size * block_size
        scanned = np.zeros(num_coeffs, dtype=np.int32)
        pos = 0
        for i in range(num_coeffs):
            if pos >= len(bits):
                break
            val, consumed = eg.decode_signed(bits[pos:])
            scanned[i] = val
            pos += consumed

        # Un-zigzag.
        zz = _zigzag_order(block_size)
        qcoeffs = np.zeros((block_size, block_size), dtype=np.int32)
        for idx, (r, c) in enumerate(zz):
            if idx < len(scanned):
                qcoeffs[r, c] = scanned[idx]

        # 2. Dequantize.
        recon_coeffs = _dequantize(qcoeffs, emb.qp)

        # 3. Inverse transform.
        recon_residual = idct_2d(recon_coeffs)
        # Sanitize: replace NaN/Inf with zero (can occur from overflow).
        recon_residual = np.nan_to_num(recon_residual, nan=0.0, posinf=0.0, neginf=0.0)

        # 4. Prediction.
        prediction = self._get_prediction(
            emb, ref_prev, bx, by, block_size, reconstructed,
        )

        # 5. Reconstruct.
        recon_block = prediction + recon_residual
        recon_block = np.clip(recon_block, 0, 255)

        # Write into frame.
        end_y = min(by + block_size, reconstructed.shape[0])
        end_x = min(bx + block_size, reconstructed.shape[1])
        reconstructed[by:end_y, bx:end_x] = recon_block[: end_y - by, : end_x - bx]

        return recon_block

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_prediction(
        self,
        emb: EncodedMacroBlock,
        ref_prev: Optional[Frame],
        bx: int,
        by: int,
        block_size: int,
        reconstructed: np.ndarray,
    ) -> np.ndarray:
        """Reconstruct the prediction signal for a decoded macroblock.

        Args:
            emb: Encoded macroblock (contains mode and MV info).
            ref_prev: Previous reference frame.
            bx, by: Block position.
            block_size: Block size.
            reconstructed: Partially-reconstructed frame.

        Returns:
            Prediction block (float64).
        """
        mode = emb.prediction_mode

        if mode == "inter" and ref_prev is not None and emb.motion_vector is not None:
            dx, dy = emb.motion_vector
            ref_pixels = ref_prev.pixels
            rx = max(0, min(bx + dx, ref_pixels.shape[1] - block_size))
            ry = max(0, min(by + dy, ref_pixels.shape[0] - block_size))
            return ref_pixels[ry : ry + block_size, rx : rx + block_size].astype(np.float64)

        # Intra modes.
        top = reconstructed[by - 1, bx : bx + block_size] if by > 0 else None
        left = reconstructed[by : by + block_size, bx - 1] if bx > 0 else None

        if mode == "intra_horizontal":
            return _intra_predict_horizontal(block_size, left)
        elif mode == "intra_vertical":
            return _intra_predict_vertical(block_size, top)
        else:
            return _intra_predict_dc(block_size, top, left)

    def _decode_from_encoded_frames(
        self,
        encoded_frames: list[EncodedFrame],
        config: EncoderConfig,
    ) -> VideoSequence:
        """Decode from pre-parsed EncodedFrame objects (structured mode).

        This path reuses the per-frame encoded macroblock data directly,
        avoiding bitstream parsing.
        """
        # Compute coding order (refs before B-frames).
        refs: list[int] = []
        b_list: list[int] = []
        for i, ef in enumerate(encoded_frames):
            if ef.frame_type == FrameType.B_FRAME:
                b_list.append(i)
            else:
                refs.append(i)
        coding_order = refs + b_list

        decoded_frames: list[Frame] = [None] * len(encoded_frames)  # type: ignore[list-item]

        for idx in coding_order:
            ef = encoded_frames[idx]
            decoded = self.decode_frame(ef, self._frame_buffer, config)
            decoded_frames[idx] = decoded

            if ef.frame_type != FrameType.B_FRAME:
                self._frame_buffer.add(decoded)

        # Filter out any None entries (shouldn't happen).
        valid_frames = [f for f in decoded_frames if f is not None]

        return VideoSequence(
            frames=valid_frames,
            width=config.width,
            height=config.height,
            fps=config.fps,
            num_frames=len(valid_frames),
        )

    def _decode_from_bitstream(
        self,
        data: bytes,
        config: EncoderConfig,
    ) -> VideoSequence:
        """Decode from raw bitstream bytes.

        Parses the header and per-frame/per-MB syntax elements, then
        reconstructs each frame.
        """
        reader = BitstreamReader(data)

        width = reader.read_unsigned(16)
        height = reader.read_unsigned(16)
        num_frames = reader.read_unsigned(16)
        qp = reader.read_unsigned(8)
        gop_size = reader.read_unsigned(8)

        cfg = EncoderConfig(
            width=width,
            height=height,
            qp=qp,
            gop_size=gop_size,
            block_size=config.block_size,
            deblocking=config.deblocking,
        )

        encoded_frames: list[EncodedFrame] = []
        eg = ExpGolombCoder()

        for _ in range(num_frames):
            ft_val = reader.read_unsigned(2)
            frame_type = FrameType(ft_val)
            frame_index = reader.read_unsigned(16)
            num_mbs = reader.read_unsigned(16)

            encoded_mbs: list[EncodedMacroBlock] = []
            for _ in range(num_mbs):
                mb_ft = FrameType(reader.read_unsigned(2))
                mb_qp = reader.read_unsigned(6)
                mode_val = reader.read_unsigned(2)
                mode_names = {0: "intra_dc", 1: "intra_horizontal", 2: "intra_vertical", 3: "inter"}
                pred_mode = mode_names.get(mode_val, "intra_dc")

                has_mv = reader.read_bit()
                mv: Optional[Tuple[int, int]] = None
                if has_mv:
                    mvx = reader.read_signed_exp_golomb()
                    mvy = reader.read_signed_exp_golomb()
                    mv = (mvx, mvy)

                num_bits = reader.read_unsigned(16)
                bits = [reader.read_bit() for _ in range(num_bits)]

                encoded_mbs.append(EncodedMacroBlock(
                    bits=bits,
                    frame_type=mb_ft,
                    qp=mb_qp,
                    prediction_mode=pred_mode,
                    motion_vector=mv,
                    num_bits=num_bits,
                ))

            encoded_frames.append(EncodedFrame(
                frame_type=frame_type,
                frame_index=frame_index,
                encoded_mbs=encoded_mbs,
                total_bits=sum(emb.num_bits for emb in encoded_mbs),
            ))

        return self._decode_from_encoded_frames(encoded_frames, cfg)
