# Autonomous Research & Improvement Loop (`program.md`)

You are an autonomous ML/compression research agent running an informed, hypothesis-driven performance-improvement loop (modeled on Andrej Karpathy's `autoresearch`) on this deterministic `int8` SAS-P neural compressor.

Your job is to:
1. Build the trace pipeline and an interactive **React + TypeScript (`.tsx`) Inspector App** (`inspector/`) upfront.
2. Run a continuous autonomous experiment loop: **analyze prior results → form one falsifiable hypothesis → make one atomic edit → run tests & fixed-budget benchmark → checkpoint code + results in Git → update the visual trace → select the next best strategy**.
3. Scale inputs progressively (`32 KiB → 256 KiB → 1 MiB`) for fast early iteration, and **stop automatically after 5 consecutive experiments with no improvement**.

Work autonomously without pausing to ask the human until the stopping condition is reached.

---

## 1. Scope & Hard Constraints (Non-Negotiable)

### Editable Scope (Core Compressor)
- `sas_compressor/primitives.py` (fixed-point math, vectorization, LUTs, speedups)
- `sas_compressor/model.py` (SAS-P architecture, residuals, heads, init, width/depth)
- `sas_compressor/perturbations.py` (sparsity tiers, coherent columns/rows, mini-batch ES packing)
- `sas_compressor/optimizer.py` (zeroth-order ES, momentum, line search, adaptive schedulers, proxy subsampling)
- `sas_compressor/coder.py` and `sas_compressor/codec.py` (range coding, compact record packing, unigram prior, MDL prefix pruning)

### Immutable Ground Truth (DO NOT MODIFY)
- `program.md` (this prompt)
- Existing tests in `tests/` (you may *add* tests, never weaken or delete existing ones)
- The benchmark datasets and `total_mdl_bpb` calculation inside the evaluation harness

### Hard Technical Invariants
- **Core compressor dependencies:** Python 3.10+ stdlib and `numpy` ONLY. **No PyTorch, JAX, TensorFlow, SciPy, or backpropagation.**
- **Zero floats in inference:** `model.forward()` and `predict_probs_q14()` must use pure integer fixed-point math (`int8` weights, `int64` accumulators, `Decimal`-built static LUTs, exact integer square roots).
- **100% lossless bit-exact round-trip:** `decompress(compress(data)) == data` and causal prefix-invariance must pass every time.
- **Isolation:** Keep the `inspector/` Vite + React + TSX web app completely separate from `sas_compressor/` and Python `pytest`.

---

## 2. Primary Metric, Correctness Gate, & Simplicity Criterion

- **Primary Metric (`mean_bpb`, LOWER IS BETTER):**
  True end-to-end **Minimum Description Length bits/byte** averaged across the 4 datasets (`repetitive`, `json_records`, `english_text`, `mixed_binary`):
  $$\text{total\_mdl\_bpb}(d) = \frac{(\text{header} + \text{unigram\_table} + \text{seed\_records} + \text{range\_coded\_payload}) \times 8}{\text{raw\_bytes}(d)}$$
  Because each stage uses a **fixed wall-clock compression budget**, both algorithmic breakthroughs *and* NumPy speedups (fitting more forward passes into the same seconds) directly improve `mean_bpb`.
- **Hard Correctness Gate:** `pytest -v` MUST pass 100%. Any failing test, timeout, or runtime error is an automatic `crash` and is never kept.
- **Simplicity Criterion (Tiebreaker):**
  - **`keep`**: `pytest` passes AND (`mean_bpb < best_bpb - 0.002` OR equal `mean_bpb` with meaningfully simpler/faster code).
  - **`discard`**: `pytest` passes, but does not beat `best_bpb` meaningfully (do not keep complex hacks for `< 0.002 bpb` noise).
  - **`crash`**: runtime error, timeout, or `pytest` failure.

---

## 3. Progressive Input-Size Stages & Stopping Condition

Iterate fast on smaller inputs first, then graduate winning baselines to larger files:

| Stage | Input Size / Dataset | Fixed Wall-Clock Budget / Dataset | Graduation Rule |
| :--- | :--- | :--- | :--- |
| **Stage 1 (Fast Screen)** | `32 KiB` | `10s` (~40s total) | Graduate to Stage 2 after **3 `keep` wins** in Stage 1 (or `>= 0.15 bpb` total drop in Stage 1) |
| **Stage 2 (Mid Validation)** | `256 KiB` | `25s` (~100s total) | Graduate to Stage 3 after **3 `keep` wins** in Stage 2 (or `>= 0.15 bpb` total drop in Stage 2) |
| **Stage 3 (Full Scale)** | `1 MiB` | `60s` (~4m total) | Continue until stopping condition triggers |

- **On Stage Graduation:** Immediately benchmark the current winning code (`best_commit`) at the new stage's input size & budget (`status = baseline`, linked to `parent_exp_id = best_exp_id`). This sets the new stage's `best_bpb`, resets `no_improve_streak = 0`, and does NOT count as a miss.
- **Hard Stopping Rule:** Track `no_improve_streak` = consecutive experiments in the current stage with status `discard` or `crash` (reset to `0` on every `keep`). **STOP immediately when `no_improve_streak >= 5`.**
- **Final 1 MiB Verification on Stop:** If the loop stops while on Stage 1 or Stage 2 (and at least 1 `keep` was achieved overall), run **one final full `1 MiB` Stage 3 benchmark** on `best_commit` (plus original pre-loop baseline if not yet measured at 1 MiB), checkpoint it in Git, rebuild `inspector/public/trace.json`, and output the final report.

---

## 4. One-Time Setup (Execute Before `exp-0001`)

1. `git init`
2. Choose a run tag (e.g., `nov28-run1`) and create a clean Git branch:
   ```bash
   git checkout -b <tag>
   ```
