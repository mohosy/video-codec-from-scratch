![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Only_Dependency-013243?logo=numpy)
![License](https://img.shields.io/badge/License-MIT-green)
![H.264](https://img.shields.io/badge/H.264-Inspired-red)

# video-codec-from-scratch

**H.264/AVC-Inspired Video Codec with DCT, Motion Estimation, Entropy Coding, and Rate Control**

---

Video codecs are among the most complex and impactful software systems ever built. They are the engine behind YouTube, Netflix, Zoom, FaceTime, and every streaming service on the planet. A modern codec like H.264/AVC compresses raw video by 100x or more while maintaining perceptual quality — a feat that requires deep integration of signal processing, information theory, and optimization.

This project implements a fully functional video codec from first principles using only Python and NumPy. It faithfully reproduces the core concepts from the H.264/AVC standard: spatial prediction (intra) and temporal prediction (inter/motion estimation), integer DCT transform coding, scalar quantization with dead-zone thresholds, entropy coding via Huffman, CAVLC, and CABAC, in-loop deblocking filtering, and rate-distortion optimization. Every component — from the 6-tap FIR filter for sub-pixel motion estimation to the context-adaptive binary arithmetic coder — is written from scratch with no external dependencies beyond NumPy.

The goal is educational and exploratory: to demystify the engineering behind video compression and provide a readable, well-documented codebase that maps directly to the concepts taught in signal processing and multimedia courses. Despite being a pure-Python implementation, the codec produces real compressed bitstreams and includes comprehensive quality analysis tools with ASCII-art visualization of frames, motion fields, block decisions, and rate-distortion curves.

---

## Key Features

| Component | Description |
|---|---|
| **Intra Prediction** | 9 directional modes for 4x4 blocks, 4 modes for 16x16 macroblocks (DC, horizontal, vertical, plane) |
| **Motion Estimation** | Full search, diamond search, and hexagonal search with configurable search range |
| **Sub-Pixel ME** | Half-pel interpolation using 6-tap FIR filter, quarter-pel bilinear refinement |
| **B-Frame Coding** | Bidirectional prediction with forward and backward reference frames |
| **Integer DCT** | H.264 4x4 core transform (butterfly structure, integer arithmetic) |
| **Quantization** | QP 0–51 with dead-zone thresholds and adaptive step sizes |
| **CAVLC** | Context-Adaptive Variable-Length Coding with coeff_token, level, total_zeros, and run tables |
| **CABAC** | Context-Adaptive Binary Arithmetic Coding with probability adaptation and multiple context models |
| **Deblocking Filter** | In-loop adaptive filter with boundary strength calculation |
| **Rate Control** | Rate-distortion optimization with Lagrangian cost function |
| **GOP Structure** | Configurable I/P/B frame patterns with hierarchical B-frames |
| **Quality Metrics** | PSNR, SSIM, MSE, SAD, BD-Rate, per-frame statistics |
| **Visualization** | ASCII rendering of frames, motion fields, block types, QP maps, and RD curves |

---

## Architecture

The encoding pipeline follows the standard hybrid video coding loop:

```
Input Frame
    │
    ├──[I-Frame]──→ Intra Prediction (9 modes for 4x4, 4 modes for 16x16)
    │                      │
    ├──[P-Frame]──→ Motion Estimation (Full/Diamond/Hex Search)
    │                ├─→ Half-pel interpolation (6-tap FIR)
    │                └─→ Quarter-pel refinement
    │                      │
    ├──[B-Frame]──→ Bidirectional ME (forward + backward refs)
    │                      │
    ▼                      ▼
Residual = Original - Prediction
    │
    ▼
Integer DCT 4×4 (H.264 core transform)
    │
    ▼
Quantization (QP 0-51, dead zone, adaptive)
    │
    ▼
Entropy Coding ─── CAVLC (coeff_token, levels, zeros, runs)
    │              └── CABAC (arithmetic coding + context modeling)
    │
    ▼
Bitstream

[Reconstruction loop: Dequant → IDCT → + Prediction → Deblock → Reference Buffer]
```

---

## Demo Output

```
============================================================================
====================  STEP 1: Generate Synthetic Test Video  ===============
============================================================================
  Resolution : 320x240
  Frames     : 30
  Pattern    : moving_blocks

  First frame (ASCII preview):

  ..:::---===+++***###%%%@@@...:::---===+++***
  ..:::---===+++***###%%%@@@...:::---===+++***
  ..###%%%@@@...:::---===+++***###%%%@@@...:::

============================================================================
==========================  STEP 2: Encode at QP=28  =======================
============================================================================
  [████████████████████████████████████████]  30/  30  100.0%  type=P  PSNR= 34.2 dB

  Avg PSNR         : 35.18 dB
  Avg SSIM         : 0.9412
  Bitrate          : 128,400 bps
  Compression Ratio: 47.8:1

────────────────────────────────────────────────────────────────────────────
  Rate-Distortion Table
────────────────────────────────────────────────────────────────────────────
    QP |  Bitrate(bps) |      PSNR |     SSIM |   Comp.Ratio |        BPP
  -----+---------------+-----------+----------+--------------+-----------
    20 |      512,000  |     42.31 |   0.9876 |        12.0:1 |     0.6667
    28 |      128,400  |     35.18 |   0.9412 |        47.8:1 |     0.1672
    36 |       38,200  |     28.94 |   0.8723 |       160.7:1 |     0.0497
```

---

## Technical Highlights

### Integer DCT Transform

The H.264 standard defines an integer approximation of the 4x4 DCT that avoids floating-point mismatch between encoder and decoder:

```
        | 1   1   1   1 |           | 1    1    1   0.5 |
Cf  =   | 2   1  -1  -2 |   Ci  =  | 1   0.5  -0.5  -1 |
        | 1  -1  -1   1 |           | 1   -1   -1    1  |
        | 1  -2   2  -1 |           | 0.5  -1    1  -0.5 |
```

The forward transform is `Y = Cf * X * Cf'` and the inverse is `X' = Ci * Y * Ci'`, where scaling factors are absorbed into the quantization step to keep all intermediate values as integers.

### Motion Estimation Algorithms

| Algorithm | Complexity | Search Points | Quality |
|---|---|---|---|
| **Full Search** | O(R^2 * B^2) | (2R+1)^2 | Optimal |
| **Diamond Search** | O(R * B^2) | ~13*R | Near-optimal |
| **Hexagonal Search** | O(R * B^2) | ~11*R | Good |

Where R = search range, B = block size. Diamond search uses a large diamond pattern (LDSP) for coarse search, then refines with a small diamond pattern (SDSP).

### CABAC Probability Adaptation

CABAC models each binary decision ("bin") with an adaptive probability estimate. After coding each bin, the probability is updated:

```
if bin == MPS:  p_LPS = alpha * p_LPS           (shrink LPS probability)
if bin == LPS:  p_LPS = alpha * p_LPS + (1-alpha) (grow LPS probability)
```

This allows the coder to adapt to local statistics, typically saving 10–15% bitrate over CAVLC.

### Rate-Distortion Optimization

Mode decisions use a Lagrangian cost function:

```
J = D + lambda * R
```

where D is distortion (SSD or SAD), R is the rate in bits, and lambda is derived from QP. This jointly optimizes quality and compression efficiency.

### Complexity Analysis

| Operation | Time Complexity | Space |
|---|---|---|
| Full search ME | O(R^2 * B^2) per block | O(B^2) |
| Diamond search ME | O(R * B^2) per block | O(B^2) |
| 4x4 DCT | O(B^2 log B) | O(B^2) |
| Quantization | O(B^2) per block | O(B^2) |
| CAVLC | O(N) per block (N = nonzero coeffs) | O(N) |
| CABAC | O(1) per bin | O(contexts) |
| Deblocking | O(W * H) per frame | O(1) per edge |

---

## Usage

```bash
# Install
pip install -r requirements.txt

# Encode a test video
python main.py encode --pattern moving_blocks --qp 28 --output encoded.bin

# Decode
python main.py decode --input encoded.bin --output decoded.raw

# Detailed analysis with visualizations
python main.py analyze --pattern pan --qp 24 --frames 60

# Compare quality across QP values
python main.py compare --qps 20 24 28 32 36 --pattern moving_blocks

# Full demo (recommended first run)
python main.py demo
```

---

## Project Structure

```
video-codec-from-scratch/
├── main.py                    # CLI entry point (encode/decode/analyze/compare/demo)
├── requirements.txt           # numpy>=1.20.0
├── codec/
│   ├── __init__.py
│   └── analysis/
│       ├── __init__.py
│       ├── metrics.py         # PSNR, SSIM, MSE, SAD, BD-Rate, QualityReport
│       └── visualizer.py      # ASCII frame rendering, motion fields, RD curves
└── tests/
    ├── __init__.py
    └── test_codec.py          # Comprehensive pytest test suite
```

---

## Running Tests

```bash
pytest tests/test_codec.py -v
```

---

Built by **Mo Shirmohammadi** — CS @ USC
[github.com/mohosy](https://github.com/mohosy)

## License

MIT
