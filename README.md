# Deterministic `int8` SAS-P Neural Compressor (Forward-Pass-Only)

A standalone, 100% bit-exact deterministic lossless data compressor in **Python + NumPy only** (zero PyTorch, JAX, TensorFlow, SciPy, or backpropagation) combining:

1. **Pure-Integer SAS-P Transformer (`int8` weights, zero floats in inference)** — Based on He & Hofmann (ICLR 2024) Simplified Transformer Blocks: true outer residual highway (`x + attn_delta + ((beta_ff * mlp_out) >> 8)`), shaped causal self-attention with no `W_V`/`W_O`/biases, single `int_rmsnorm(x)` per block, untied `lm_head`, and a static 256-byte zero-float unigram logit prior.
2. **Forward-Pass-Only Mini-Batch Evolution Strategy (`ES`)** — Antithetic (`+/-`) zeroth-order optimization with a single-matrix sparsity ladder (dense 1-matrix, 15% sparse, 1–2 coherent full rows/columns), split `body`/`head` persistent scales, zero-delta anti-truncation, overshoot hysteresis, exact bit-identical `EvalCache` activation caching, and held-out validation MDL prefix pruning.
3. **Winning-Seed Replay + 14-Bit Integer Range Coder** — Only accepted compact **8-byte `BatchStepRecord`** seeds (`VERSION = 5`) are stored in the header. Decompression replays those exact seeds via the single-source-of-truth `apply_batch_step()` and decodes the 14-bit range-coded bitstream byte-for-byte losslessly.
4. **Autonomous Research Loop & React/TSX Inspector** — Progressive fixed-budget evaluation harness (`32 KiB → 256 KiB → 1 MiB`) and a standalone Vite + React + TypeScript dashboard (`inspector/`) for visualizing every experiment's `total_mdl_bpb`, hypothesis, and git checkpoint.

---

## Hard Technical Invariants

- **Dependencies (Core Compressor):** Python 3.10+ stdlib and `numpy` only.
- **Zero Floats in Inference & Coding:** All forward-pass arithmetic (matmul, RMSNorm, shaped attention, ReLU, softmax, CDF normalization, range coding) uses exact integer fixed-point math (`int8` weights in `[-127, 127]`, `int32`/`int64` accumulators).
- **Cross-Platform Bit-Exactness:**
  - Static `EXP_LUT`, `LOG2_LUT`, and `LOG_PRIOR_LUT` built at import time via `decimal.Decimal` (`prec = 50`).
  - Exact integer square roots via `math.isqrt`.
  - Deterministic PRNG via explicitly seeded `np.random.Generator(np.random.PCG64(seed))`.
- **Exact Lossless Round-Trip:** `decompress(compress(data)) == data` and causal prefix-invariance verified byte-for-byte.
- **Single Source of Truth:** Both encoder (`optimizer.py`) and decoder (`codec.py`) apply weight updates exclusively through `apply_batch_step(model, record)`.

---

## Repository Layout

```text
es-transformer/
├── sas_compressor/
│   ├── primitives.py     # Q7/Q8/Q12/Q14 integer math, Decimal LUTs, softmax, int_rmsnorm, int_linear, unigram prior
│   ├── model.py          # SAS-P Transformer (int8 weights), EvalCache, KV-cache, body/head parameter groups
│   ├── perturbations.py  # 8-byte BatchStepRecord, PCG64 single-matrix sparsity ladder, shared apply_batch_step()
│   ├── optimizer.py      # Forward-pass-only Mini-Batch ES, split body/head scales, adaptive scheduler, val MDL guard
│   ├── coder.py          # 32-bit byte-renormalizing 14-bit integer range coder + VERSION=5 bitstream framing
│   ├── codec.py          # Public compress() / decompress() / compress_with_stats() API with winning-seed replay
│   ├── benchmark.py      # End-to-end benchmark vs unigram, gzip, lzma + Shannon byte entropy + CSV trajectories
│   └── tests/            # 60 unit & round-trip tests (primitives, model, coder, roundtrip, prefix-invariance)
├── autoresearch/
│   ├── eval_harness.py   # Fixed wall-clock budget progressive evaluation harness (Stage 1/2/3)
│   ├── trace_builder.py  # Builds inspector/public/trace.json from results.jsonl
│   └── results.jsonl     # Append-only log of all autonomous research experiments
├── inspector/            # Isolated Vite + React + TypeScript (.tsx) experiment trace dashboard
├── program.md            # Autonomous research loop specification
├── AGENTS.md             # Agent guidelines and invariants for this repository
└── README.md             # This file
```

---

## Quick Start

### 1. Run the Test Suite
```bash
python -m pytest -v
```

### 2. Compress & Decompress in Python
```python
from sas_compressor.codec import compress, decompress

raw = b"the quick brown fox jumps over the lazy dog " * 64
blob = compress(raw)
assert decompress(blob) == raw
```

### 3. Run Benchmarks
```bash
# End-to-end benchmark (size, bpb, Shannon byte entropy, trajectory CSVs)
python -m sas_compressor.benchmark --size 1048576 --steps 200

# Fixed-budget autonomous research harness (Stage 1: 32 KiB/10s, Stage 2: 256 KiB/25s, Stage 3: 1 MiB/60s)
python -m autoresearch.eval_harness --stage 3
```

### 4. Launch the React + TypeScript Inspector UI
```bash
npm --prefix inspector install
npm --prefix inspector run dev
```
Open `http://localhost:5173/` to inspect experiment progression, per-dataset `total_mdl_bpb`, hypotheses, and git commits from `inspector/public/trace.json`.

---

## Stage 3 (`1 MiB / 60s`) Results

Current best (`exp-0021`, commit `9f68191`, wider 2-layer SAS-P: `d_model=48, n_heads=3, d_ff=96, n_layers=2`):

| Dataset (`1 MiB`) | Raw Bytes | Compressed Bytes | SAS-P MDL (bpb) | Unigram Baseline (bpb) | vs. Unigram |
|---|---:|---:|---:|---:|---:|
| `repetitive` | 1,048,576 | **137,129** | **1.0462** | 3.9036 | **−2.8574** |
| `json_records` | 1,048,576 | **362,485** | **2.7655** | 4.4427 | **−1.6772** |
| `english_text` | 1,048,576 | **496,761** | **3.7900** | 4.3470 | **−0.5570** |
| `mixed_binary` | 1,048,576 | **689,295** | **5.2589** | 6.7532 | **−1.4943** |
| **Mean** | **1,048,576** | **421,418** | **3.2152** | **4.8616** | **−1.6465** |

*(Note: 4-layer depth `exp-0020` reached **0.9732 bpb** on `repetitive`, while wider 2-layer `exp-0021` achieved the lowest overall `mean_bpb = 3.2152 bpb` under the 60s fixed wall-clock budget.)*
