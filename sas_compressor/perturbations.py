"""Deterministic mini-batch single-matrix sparse & structured perturbation engine.

Single source of truth for applying Mini-Batch Evolutionary Strategy (ES)
weight updates (`BatchStepRecord`, `K = 8`) to `SASPModel` in both the encoder
(`optimizer.py`) and decoder (`codec.py`). All randomness uses
`np.random.Generator(np.random.PCG64(seed))` and all weight arithmetic uses
`int32` accumulation with strict clipping to `[-127, 127]` before casting back
to `int8`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GROUP_BODY: int = 0
GROUP_HEAD: int = 1

MODE_COARSE_SPARSE: int = 0
MODE_MEDIUM_SPARSE: int = 1
MODE_ULTRA_SPARSE: int = 2

# Backwards-compatible mode aliases
MODE_DENSE_SINGLE: int = MODE_COARSE_SPARSE
MODE_STRUCTURED_SURGICAL: int = MODE_ULTRA_SPARSE
MODE_ISOTROPIC: int = MODE_COARSE_SPARSE
MODE_SPARSE: int = MODE_MEDIUM_SPARSE
MODE_LOW_RANK: int = MODE_ULTRA_SPARSE

BATCH_K: int = 8

_VALID_GROUPS = (GROUP_BODY, GROUP_HEAD)
_VALID_MODES = (MODE_COARSE_SPARSE, MODE_MEDIUM_SPARSE, MODE_ULTRA_SPARSE)


@dataclass(frozen=True)
class BatchStepRecord:
    """Immutable compact 8-byte record of one accepted mini-batch ES step."""

    master_seed: int
    sign_mask: int
    scale: int
    group: int
    mode: int

    def __post_init__(self) -> None:
        if not (0 <= self.master_seed <= 0xFFFFFFFF):
            raise ValueError(f"master_seed must be uint32, got {self.master_seed}")
        if not (0 <= self.sign_mask <= 0xFFFF):
            raise ValueError(f"sign_mask must be uint16, got {self.sign_mask}")
        if not (1 <= self.scale <= 255):
            raise ValueError(f"scale must be in [1, 255], got {self.scale}")
        if self.group not in _VALID_GROUPS:
            raise ValueError(f"group must be one of {_VALID_GROUPS}, got {self.group}")
        if self.mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {self.mode}")

    @property
    def group_and_mode(self) -> int:
        """Pack `(group << 4) | mode` into a single uint8 byte."""
        return ((int(self.group) & 0x0F) << 4) | (int(self.mode) & 0x0F)


# Alias for legacy callers
StepRecord = BatchStepRecord


def encode_sign_mask(signs: dict[int, int]) -> int:
    """Encode `{k: sign}` (`sign in {-1, 0, +1}`, `0 <= k < 8`) into a 16-bit mask.

    2-bit lane encoding at shift `2 * k`:
    - `0b00`: skip (`0`)
    - `0b01`: `+1`
    - `0b10`: `-1`
    """
    mask = 0
    for k, sign in signs.items():
        idx = int(k)
        if not (0 <= idx < BATCH_K):
            raise ValueError(f"Sub-candidate index out of range [0, {BATCH_K - 1}]: {idx}")
        if sign == 1:
            code = 0b01
        elif sign == -1:
            code = 0b10
        elif sign == 0:
            code = 0b00
        else:
            raise ValueError(f"sign must be -1, 0, or +1, got {sign}")
        mask |= code << (2 * idx)
    return mask


def decode_sign_mask(sign_mask: int) -> list[int]:
    """Decode a 16-bit `sign_mask` into a length-8 list of signs in `{-1, 0, +1}`."""
    m = int(sign_mask)
    if not (0 <= m <= 0xFFFF):
        raise ValueError(f"sign_mask must be uint16, got {sign_mask}")
    signs: list[int] = []
    for k in range(BATCH_K):
        code = (m >> (2 * k)) & 0b11
        if code == 0b00:
            signs.append(0)
        elif code == 0b01:
            signs.append(1)
        elif code == 0b10:
            signs.append(-1)
        else:
            raise ValueError(f"Invalid 2-bit sign code 0b11 at lane {k}")
    return signs


def derive_sub_seeds(master_seed: int) -> list[int]:
    """Deterministically derive `BATCH_K` (8) uint32 sub-seeds via `PCG64(master_seed)`."""
    rng = np.random.Generator(np.random.PCG64(int(master_seed)))
    arr = rng.integers(0, 1 << 32, size=BATCH_K, dtype=np.uint64)
    return [int(x) for x in arr]


def _group_matrix_names(model, group: int) -> list[str]:
    """Return ordered parameter names belonging to `group` (`GROUP_BODY` or `GROUP_HEAD`)."""
    if group == GROUP_BODY and hasattr(model, "body_matrix_names"):
        names = list(model.body_matrix_names())
        if names:
            return names
    elif group == GROUP_HEAD and hasattr(model, "head_matrix_names"):
        names = list(model.head_matrix_names())
        if names:
            return names
    return sorted(model.params.keys())


def _generate_single_matrix_delta(
    params: dict[str, np.ndarray],
    matrix_names: list[str],
    sub_seed: int,
    mode: int,
) -> tuple[str, np.ndarray]:
    """Deterministically select ONE matrix from `matrix_names` and build its `int32` delta.

    Modes:
    - `0` (`MODE_COARSE_SPARSE`): 100% dense `{-1, +1}` entries in the selected matrix.
    - `1` (`MODE_MEDIUM_SPARSE`): 15% sparse (`min(N, max(64, (15 * N) // 100))`).
    - `2` (`MODE_ULTRA_SPARSE`): 1 to 2 full rows or columns for 2D matrices;
      100% of entries for 1D tensors.
    """
    if mode not in _VALID_MODES:
        raise ValueError(f"Unknown perturbation mode: {mode}")
    if not matrix_names:
        raise ValueError("matrix_names must be non-empty")

    rng = np.random.Generator(np.random.PCG64(int(sub_seed)))
    mat_idx = int(rng.integers(0, len(matrix_names)))
    key = matrix_names[mat_idx]
    arr = params[key]
    shape = arr.shape
    n = int(arr.size)

    if n == 0:
        return key, np.zeros(shape, dtype=np.int32)

    if mode == MODE_COARSE_SPARSE:
        delta = (
            rng.integers(0, 2, size=shape, dtype=np.int32) * np.int32(2) - np.int32(1)
        ).astype(np.int32)
        return key, delta

    if mode == MODE_MEDIUM_SPARSE:
        k = min(n, max(64, (15 * n) // 100))
        idx = rng.choice(n, size=k, replace=False)
        noise = (
            rng.integers(0, 2, size=k, dtype=np.int32) * np.int32(2) - np.int32(1)
        ).astype(np.int32)
        delta = np.zeros(shape, dtype=np.int32)
        delta.reshape(-1)[idx] = noise
        return key, delta

    # MODE_ULTRA_SPARSE (mode == 2): 1 to 2 full rows or columns for 2D matrices
    if arr.ndim == 2:
        rows, cols = shape
        axis = int(rng.integers(0, 2))
        delta = np.zeros(shape, dtype=np.int32)
        if axis == 0:
            c = min(rows, int(rng.integers(1, 3)))
            sel = rng.choice(rows, size=c, replace=False)
            noise = (
                rng.integers(0, 2, size=(c, cols), dtype=np.int32) * np.int32(2)
                - np.int32(1)
            ).astype(np.int32)
            delta[sel, :] = noise
        else:
            c = min(cols, int(rng.integers(1, 3)))
            sel = rng.choice(cols, size=c, replace=False)
            noise = (
                rng.integers(0, 2, size=(rows, c), dtype=np.int32) * np.int32(2)
                - np.int32(1)
            ).astype(np.int32)
            delta[:, sel] = noise
        return key, delta

    delta = (
        rng.integers(0, 2, size=shape, dtype=np.int32) * np.int32(2) - np.int32(1)
    ).astype(np.int32)
    return key, delta


def apply_batch_step(model, record: BatchStepRecord) -> None:
    """Apply `BatchStepRecord` in-place to `model.params` (single source of truth).

    Derives 8 `uint32` sub-seeds from `PCG64(record.master_seed)`, selects the
    target group's matrix list (`body_matrix_names()` or `head_matrix_names()`),
    accumulates `sign_k * base_noise * record.scale` in `int32` per touched
    matrix for every active lane in `record.sign_mask`, and clips strictly to
    `[-127, 127]` before casting back to `int8`.
    """
    signs = decode_sign_mask(record.sign_mask)
    if not any(signs):
        return

    sub_seeds = derive_sub_seeds(record.master_seed)
    matrix_names = _group_matrix_names(model, record.group)
    scale_i32 = np.int32(int(record.scale))

    accum: dict[str, np.ndarray] = {}
    for k in range(BATCH_K):
        sign_k = signs[k]
        if sign_k == 0:
            continue
        key, base_noise = _generate_single_matrix_delta(
            model.params,
            matrix_names,
            sub_seeds[k],
            record.mode,
        )
        if base_noise.size == 0:
            continue
        contrib = (np.int32(sign_k) * scale_i32) * base_noise
        if key in accum:
            accum[key] = accum[key] + contrib
        else:
            accum[key] = contrib

    for key, delta in accum.items():
        w = model.params[key].astype(np.int32)
        model.params[key] = np.clip(w + delta, -127, 127).astype(np.int8)


apply_perturbation = apply_batch_step
apply_step = apply_batch_step
