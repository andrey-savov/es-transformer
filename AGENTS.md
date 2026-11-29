# AGENTS.md

Guidelines for coding and research agents working in `es-transformer`.

## Non-Negotiable Technical Invariants
1. **Dependencies (`sas_compressor/`):** Python 3.10+ standard library and `numpy` ONLY. Never import PyTorch, JAX, TensorFlow, SciPy, or external ML libraries in `sas_compressor/`.
2. **Zero Floats in Inference & Coding:** `sas_compressor/primitives.py` (outside import-time `decimal.Decimal(prec=50)` LUT builders), `model.py`, `coder.py`, `perturbations.py`, and `codec.py` must contain **zero** floating-point constants, **zero** true-division (`/`) operators, and **zero** float/exp/sqrt/log calls.
3. **Bit-Exact Determinism:**
   - Static LUTs (`EXP_LUT`, `LOG2_LUT`, `LOG_PRIOR_LUT`) must be generated via `decimal.Decimal` with `prec >= 40`.
   - Integer square roots must use Python's exact `math.isqrt`.
   - All PRNG draws must use explicitly seeded `np.random.Generator(np.random.PCG64(seed))`.
4. **No `int8` Wrap-Around:** Every weight update must accumulate in `int32`/`int64` and clip strictly to `[-127, 127]` before casting back to `np.int8`.
5. **Single Source of Truth:** Both the encoder (`optimizer.py`) and decoder (`codec.py`) MUST apply weight perturbations exclusively through `apply_batch_step` (`apply_perturbation` / `apply_step`) in `sas_compressor/perturbations.py`.
6. **Container Versioning:** Bump `VERSION` in `sas_compressor/coder.py` whenever the binary bitstream framing or `BatchStepRecord` semantics change.
7. **Lossless Round-Trip & Causal Invariance:** `decompress(compress(data)) == data` and causal prefix-invariance (`forward_logits(tokens[:k]) == forward_logits(tokens)[:k]`) must always pass bit-for-bit.
8. **Isolation:** Keep `inspector/` (Vite + React + TypeScript) strictly isolated from `sas_compressor/` and `pytest`.

## Immutable Paths (During Autonomous Research)
- `program.md` — do not modify.
- Existing tests in `sas_compressor/tests/` — you may *add* tests, never weaken or delete existing ones.
- Dataset generation and `total_mdl_bpb` calculation in `autoresearch/eval_harness.py`.

## Verification Commands
```bash
# Full Python test suite (must pass 100%)
python -m pytest -v

# Fixed-budget evaluation harness (Stage 1: 32 KiB/10s, Stage 2: 256 KiB/25s, Stage 3: 1 MiB/60s)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m autoresearch.eval_harness --stage 1

# Rebuild Inspector trace JSON from autoresearch/results.jsonl
python -m autoresearch.trace_builder

# Type-check and build Inspector UI
npm --prefix inspector run build
```

## Git Conventions
- Work on experiment branches (e.g., `nov28-run1`) and checkpoint one atomic hypothesis per commit.
- Never commit `inspector/node_modules/`, `inspector/dist/`, `__pycache__/`, `.pytest_cache/`, or generated trajectory CSV folders (all excluded via `.gitignore`).
- Update `autoresearch/results.jsonl` and `inspector/public/trace.json` after every experiment (including `discard` and `crash` runs).
