# Deterministic `int8` Neural Data Compressor (ES-Transformer)

A standalone, 100% bit-exact [lossless data compression](https://en.wikipedia.org/wiki/Lossless_compression) engine written in pure Python and [NumPy](https://numpy.org/)—with no [PyTorch](https://pytorch.org/), [JAX](https://docs.jax.dev/), [TensorFlow](https://www.tensorflow.org/), or [SciPy](https://scipy.org/).

To compress a file, it fits a tiny, 8-bit integer [Transformer](https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture)) directly to your data **without [backpropagation](https://en.wikipedia.org/wiki/Backpropagation)**, packs only the winning random seeds into the file header, and encodes every byte with an exact integer [range coder](https://en.wikipedia.org/wiki/Range_coding). Because every single operation runs in exact integer math, decompression produces the exact original bytes on any machine.

---

## Why This Is Interesting

Most neural compressors run into two practical roadblocks:

1. **Floating-point drift breaks lossless decoding.** Standard [neural networks](https://en.wikipedia.org/wiki/Neural_network_(machine_learning)) rely on [floating-point arithmetic](https://en.wikipedia.org/wiki/Floating-point_arithmetic), where tiny rounding differences across CPUs, GPUs, or math libraries can shift predicted probabilities by a hair—and in lossless coding, even a single-bit mismatch corrupts the rest of the stream. Here, the entire predictor and coder use [fixed-point arithmetic](https://en.wikipedia.org/wiki/Fixed-point_arithmetic) with zero floats anywhere in inference or coding.
2. **Storing model weights usually eats up the savings.** If you train a model specifically for one file, shipping its weights alongside the compressed data can make the output *larger* than the input. Instead of saving weights, this compressor searches for good weight updates by testing random perturbations from a seeded [pseudorandom number generator (PRNG)](https://en.wikipedia.org/wiki/Pseudorandom_number_generator) and stores only **8-byte records** of the winning seeds. Both the model updates and the encoded bytes count toward the final file size—a direct, self-contained application of the [Minimum Description Length (MDL)](https://en.wikipedia.org/wiki/Minimum_description_length) principle.

---

## How It Works

### 1. A Tiny Integer-Only Neural Predictor (SAS-P Transformer)
The byte predictor is a compact Transformer modeled on [He & Hofmann (ICLR 2024), *"Simplifying Transformer Blocks"*](https://arxiv.org/abs/2311.01906) (SAS-P: Simplified Attention Sub-block, Parallel):

- **Streamlined architecture:** Each layer uses a single outer [residual connection](https://en.wikipedia.org/wiki/Residual_neural_network) (`x + attn_delta + ((beta_ff * mlp_out) >> 8)`), causal [self-attention](https://en.wikipedia.org/wiki/Attention_(machine_learning)) with no `W_V`/`W_O` projections or bias terms, one integer [RMSNorm](https://arxiv.org/abs/1910.07467) per block, [ReLU](https://en.wikipedia.org/wiki/Rectifier_(neural_networks)) activations, an untied output head (`lm_head`), and a static 256-byte [unigram language model](https://en.wikipedia.org/wiki/N-gram) prior.
- **Pure integer arithmetic:** All weights are [quantized](https://en.wikipedia.org/wiki/Quantization_(signal_processing)) to signed [8-bit integers](https://en.wikipedia.org/wiki/Integer_(computer_science)) (`[-127, 127]`), while [matrix multiplications](https://en.wikipedia.org/wiki/Matrix_multiplication) and updates accumulate in 32-bit/64-bit integers and clip strictly back to `[-127, 127]` to avoid wrap-around.
- **Exact non-linearities:** Functions like `exp`, `log2`, and log-priors are served from static [lookup tables](https://en.wikipedia.org/wiki/Lookup_table) built once at import time with 50-digit precision using Python's [`decimal.Decimal`](https://docs.python.org/3/library/decimal.html), and square roots use exact [integer square roots](https://en.wikipedia.org/wiki/Integer_square_root) ([`math.isqrt`](https://docs.python.org/3/library/math.html#math.isqrt)).

### 2. Learning Without Backpropagation (Evolution Strategy)
Rather than computing gradients, the encoder adapts the model to your file using a forward-pass-only [evolution strategy](https://en.wikipedia.org/wiki/Evolution_strategy)—a method from [derivative-free optimization](https://en.wikipedia.org/wiki/Derivative-free_optimization):

- **Trial-and-error in pairs:** On each step, the optimizer draws a candidate weight perturbation from a seeded [PCG64](https://www.pcg-random.org/) generator and evaluates both `+delta` and `-delta` using [antithetic variates](https://en.wikipedia.org/wiki/Antithetic_variates).
- **Structured, fast search:** Each step mutates a single weight matrix along a sparsity ladder (full dense matrix, 15% sparse, or 1–2 full rows/columns), maintains separate adaptive step scales for the model body and output head, reuses unchanged activations via an exact `EvalCache`, and prunes trailing updates on a held-out validation slice if they do not improve total compressed size (MDL).

### 3. Winning-Seed Replay
Only accepted updates are saved. Each winning step is serialized as a compact **8-byte `BatchStepRecord`** inside the `VERSION = 5` container header.

When decompressing, the decoder starts from the exact same initial weights and replays those 8-byte records in order through the shared `apply_batch_step()` function—rebuilding the exact same trained model bit for bit without ever transmitting raw weight matrices.

### 4. Exact Integer Range Coding
For each byte position, the Transformer converts its integer logits into probabilities via integer [softmax](https://en.wikipedia.org/wiki/Softmax_function) and builds a 14-bit [cumulative distribution function (CDF)](https://en.wikipedia.org/wiki/Cumulative_distribution_function). A 32-bit byte-renormalizing range coder (a fast integer form of [arithmetic coding](https://en.wikipedia.org/wiki/Arithmetic_coding)) encodes each byte near its [Shannon entropy](https://en.wikipedia.org/wiki/Entropy_(information_theory)) limit. Because encoder and decoder run the exact same [deterministic algorithm](https://en.wikipedia.org/wiki/Deterministic_algorithm), `decompress(compress(data)) == data` holds byte for byte.

---

## Core Engineering Guarantees

- **Minimal dependencies:** Python 3.10+ standard library and `numpy` only in `sas_compressor/`.
- **Zero floats in inference and coding:** Every math step from embeddings to range coding is integer-only.
- **Cross-platform bit-exactness:** High-precision `decimal.Decimal` LUTs (`prec = 50`), exact `math.isqrt`, and explicitly seeded `np.random.Generator(np.random.PCG64(seed))`.
- **Single source of truth:** Both the encoder (`optimizer.py`) and decoder (`codec.py`) apply weight updates exclusively through `apply_batch_step()` in `perturbations.py`.
- **Verified round-trip and causality:** Every change is checked for exact `decompress(compress(data)) == data` and causal prefix-invariance (`forward_logits(tokens[:k]) == forward_logits(tokens)[:k]`).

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
Compare the neural compressor against a unigram baseline, [gzip](https://en.wikipedia.org/wiki/Gzip), and [LZMA](https://en.wikipedia.org/wiki/Lempel%E2%80%93Ziv%E2%80%93Markov_chain_algorithm), or run the progressive fixed-budget research harness:

```bash
# End-to-end benchmark (compressed size, bits per byte, Shannon entropy, CSV trajectories)
python -m sas_compressor.benchmark --size 1048576 --steps 200

# Fixed-budget evaluation harness:
#   Stage 1: 32 KiB / 10s   |   Stage 2: 256 KiB / 25s   |   Stage 3: 1 MiB / 60s
python -m autoresearch.eval_harness --stage 3
```

### 4. Launch the Experiment Inspector UI
An isolated [Vite](https://vite.dev/) + [React](https://react.dev/) + [TypeScript](https://www.typescriptlang.org/) dashboard visualizes experiment progress, per-dataset `total_mdl_bpb`, hypotheses, and git checkpoints from `inspector/public/trace.json`:

```bash
npm --prefix inspector install
npm --prefix inspector run dev
```
Then open `http://localhost:5173/` in your browser.

---

## Stage 3 (`1 MiB / 60s`) Results

Results are reported in **bits per byte (bpb)** for the complete self-contained output (`total_mdl_bpb` = seed header + range-coded payload; uncompressed data is `8.0000 bpb`, lower is better).

Current best: **`exp-0021`** (commit `9f68191`, wider 2-layer SAS-P: `d_model=48, n_heads=3, d_ff=96, n_layers=2`):

| Dataset (`1 MiB`) | Raw Bytes | Compressed Bytes | SAS-P MDL (bpb) | Unigram Baseline (bpb) | vs. Unigram |
|---|---:|---:|---:|---:|---:|
| `repetitive` | 1,048,576 | **137,129** | **1.0462** | 3.9036 | **−2.8574** |
| `json_records` | 1,048,576 | **362,485** | **2.7655** | 4.4427 | **−1.6772** |
| `english_text` | 1,048,576 | **496,761** | **3.7900** | 4.3470 | **−0.5570** |
| `mixed_binary` | 1,048,576 | **689,295** | **5.2589** | 6.7532 | **−1.4943** |
| **Mean** | **1,048,576** | **421,418** | **3.2152** | **4.8616** | **−1.6465** |

*(Note: A deeper 4-layer variant, `exp-0020`, reached **0.9732 bpb** on `repetitive`, while the wider 2-layer `exp-0021` achieved the best overall `mean_bpb = 3.2152 bpb` under the 60-second wall-clock budget.)*

---

## Repository Layout

```text
es-transformer/
├── sas_compressor/
│   ├── primitives.py     # Fixed-point integer math (Q7/Q8/Q12/Q14), Decimal LUTs, softmax, int_rmsnorm, unigram prior
│   ├── model.py          # Integer SAS-P Transformer (int8 weights), EvalCache, KV-cache, body/head parameter groups
│   ├── perturbations.py  # 8-byte BatchStepRecord, PCG64 single-matrix sparsity ladder, shared apply_batch_step()
│   ├── optimizer.py      # Forward-pass-only Mini-Batch ES, split body/head scales, adaptive scheduler, validation MDL guard
│   ├── coder.py          # 32-bit byte-renormalizing 14-bit integer range coder + VERSION=5 bitstream framing
│   ├── codec.py          # Public compress() / decompress() / compress_with_stats() API with winning-seed replay
│   ├── benchmark.py      # End-to-end benchmark vs. unigram, gzip, and LZMA + Shannon byte entropy + CSV trajectories
│   └── tests/            # Unit & round-trip test suite (primitives, model, coder, roundtrip, prefix-invariance)
├── autoresearch/
│   ├── eval_harness.py   # Progressive fixed-wall-clock evaluation harness (Stage 1 / 2 / 3)
│   ├── trace_builder.py  # Builds inspector/public/trace.json from results.jsonl
│   └── results.jsonl     # Append-only log of all autonomous research experiments
├── inspector/            # Isolated Vite + React + TypeScript (.tsx) experiment trace dashboard
├── program.md            # Autonomous research loop specification
├── AGENTS.md             # Coding invariants and agent guidelines
└── README.md             # This file
```
