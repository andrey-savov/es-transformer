"""Forward-pass-only Mini-Batch Evolutionary Strategy (ES) optimizer (v5).

Optimizes an integer-quantized `SASPModel` directly against exact integer
sequence NLL without backpropagation or floating-point arithmetic, using:
- Split `body` (80%, init=8, max=64) and `head` (20%, init=4, max=16) groups
- Persistent per-`(group, mode)` scales and 6-miss overshoot hysteresis
- Zero-delta anti-truncation rule (doubles scale on exact all-tie no-ops)
- Mini-Batch ES (`K = 8` antithetic probes per step, combining top `m <= 4`
  winners vs best single winner) with doubling + overshoot midpoint line search
- Decoupled stepping-stone search + post-search optimal integer MDL prefix
  commit against `BATCH_STEP_RECORD_BYTES` (8 bytes/step)
- Per-group adaptive tier step-down + reward-weighted bandit mode scheduler
- Full trajectory logging and CSV export
"""

from __future__ import annotations

import csv
import os
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from sas_compressor.coder import BATCH_STEP_RECORD_BYTES
from sas_compressor.perturbations import (
    BATCH_K,
    GROUP_BODY,
    GROUP_HEAD,
    MODE_COARSE_SPARSE,
    MODE_MEDIUM_SPARSE,
    MODE_ULTRA_SPARSE,
    BatchStepRecord,
    apply_batch_step,
    encode_sign_mask,
)
from sas_compressor.primitives import LOG_SCALE


@dataclass
class OptimizerConfig:
    """Configuration for the Mini-Batch ES optimizer."""

    max_steps: int = 200
    base_seed: int = 1000
    body_init_scale: int = 8
    body_max_scale: int = 64
    head_init_scale: int = 4
    head_max_scale: int = 16
    min_scale: int = 1
    body_prob_pct: int = 80
    max_winners: int = 4
    mode_schedule: tuple[int, ...] = (
        MODE_COARSE_SPARSE,
        MODE_MEDIUM_SPARSE,
        MODE_ULTRA_SPARSE,
    )
    groups: tuple[int, ...] = (GROUP_BODY, GROUP_HEAD)
    patience: int = 6
    eval_max_bytes: int | None = 1024
    mdl_guard: bool = True
    # Optional overrides applied uniformly to all groups when explicitly set
    init_scale: int | None = None
    max_scale: int | None = None
    # Optional wall-clock optimization budget in seconds (outer step-loop stop only)
    time_budget_s: float | None = None


@dataclass
class TrajectoryEntry:
    """Per-step optimization telemetry record."""

    step: int
    seed: int
    group: int
    mode: int
    scale: int
    winners: int
    sign_mask: int
    accepted: bool
    loss_before: int
    loss_after: int
    best_loss: int
    backtracked: bool
    zero_delta: bool = False


@dataclass
class OptimizationResult:
    """Result of running `optimize_model`."""

    accepted_steps: list[BatchStepRecord]
    trajectory: list[TrajectoryEntry]
    initial_loss: int
    final_loss: int


def _select_eval_data(
    data: bytes,
    context_len: int,
    eval_max_bytes: int | None,
) -> bytes:
    """Deterministically sample up to `eval_max_bytes` aligned to `context_len` blocks.

    When `eval_max_bytes` is None or `len(data) <= eval_max_bytes`, returns
    `data` unchanged. Otherwise selects evenly strided full `context_len`
    blocks across `data` using pure integer arithmetic.
    """
    if eval_max_bytes is None or eval_max_bytes <= 0 or len(data) <= eval_max_bytes:
        return data

    ctx = max(1, int(context_len))
    total_full_blocks = len(data) // ctx
    max_blocks = max(1, int(eval_max_bytes) // ctx)

    if total_full_blocks <= max_blocks:
        return data[: int(eval_max_bytes)]

    if max_blocks == 1:
        return data[:ctx]

    chunks: list[bytes] = []
    span = total_full_blocks - 1
    denom = max_blocks - 1
    for i in range(max_blocks):
        blk_idx = (i * span) // denom
        start = blk_idx * ctx
        chunks.append(data[start : start + ctx])
    return b"".join(chunks)


def _evaluate_candidate(
    candidate,
    base_params: dict[str, np.ndarray],
    record: BatchStepRecord,
    data: bytes,
) -> int:
    """Reset `candidate.params` to `base_params`, apply `record`, and score loss.

    `apply_batch_step` allocates new arrays only for the touched matrix(es), so
    shallow-copying the dict mapping leaves `base_params` untouched and fast.
    """
    candidate.params = dict(base_params)
    apply_batch_step(candidate, record)
    loss, _ = candidate.evaluate_sequence_loss(data)
    return int(loss)


def optimize_model(
    model,
    data: bytes,
    config: OptimizerConfig | None = None,
) -> OptimizationResult:
    """Optimize `model` in-place to minimize integer NLL on `data`.

    Every committed update is applied through `apply_batch_step(model, rec)`
    and recorded in `result.accepted_steps`, guaranteeing that replaying
    `accepted_steps` on a fresh clone of the initial model reproduces
    bit-identical weights.
    """
    if config is None:
        config = OptimizerConfig()

    if len(data) == 0:
        return OptimizationResult(
            accepted_steps=[],
            trajectory=[],
            initial_loss=0,
            final_loss=0,
        )

    model_cfg = getattr(model, "config", None)
    context_len = int(getattr(model_cfg, "context_len", 32)) if model_cfg is not None else 32
    eval_data = _select_eval_data(data, context_len, config.eval_max_bytes)

    initial_loss = int(model.evaluate_sequence_loss(eval_data)[0])
    if config.max_steps <= 0:
        return OptimizationResult(
            accepted_steps=[],
            trajectory=[],
            initial_loss=initial_loss,
            final_loss=initial_loss,
        )

    min_scale = max(1, int(config.min_scale))
    overshoot_limit = max(1, int(config.patience))
    max_winners = max(1, min(BATCH_K, int(config.max_winners)))
    body_prob_pct = max(0, min(100, int(config.body_prob_pct)))

    raw_modes = config.mode_schedule if config.mode_schedule else (MODE_COARSE_SPARSE,)
    modes = tuple(dict.fromkeys(int(m) for m in raw_modes))
    raw_groups = config.groups if config.groups else (GROUP_BODY, GROUP_HEAD)
    groups = tuple(dict.fromkeys(int(g) for g in raw_groups))

    # Split persistent scales and max scales per group
    max_scale_by_group: dict[int, int] = {}
    init_scale_by_group: dict[int, int] = {}
    for g in groups:
        if config.max_scale is not None:
            g_max = max(min_scale, int(config.max_scale))
        elif g == GROUP_BODY:
            g_max = max(min_scale, int(config.body_max_scale))
        else:
            g_max = max(min_scale, int(config.head_max_scale))

        if config.init_scale is not None:
            g_init = max(min_scale, min(g_max, int(config.init_scale)))
        elif g == GROUP_BODY:
            g_init = max(min_scale, min(g_max, int(config.body_init_scale)))
        else:
            g_init = max(min_scale, min(g_max, int(config.head_init_scale)))

        max_scale_by_group[g] = g_max
        init_scale_by_group[g] = g_init

    # Snapshot initial weights for post-search optimal MDL prefix replay
    initial_params = {k: v.copy() for k, v in model.params.items()}

    # Independent persistent state per (group, mode)
    scale_by_gm: dict[tuple[int, int], int] = {
        (g, m): init_scale_by_group[g] for g in groups for m in modes
    }
    consec_overshoots: dict[tuple[int, int], int] = {
        (g, m): 0 for g in groups for m in modes
    }
    win: dict[tuple[int, int], deque[tuple[int, int]]] = {
        (g, m): deque(maxlen=20) for g in groups for m in modes
    }
    active_mode_by_group: dict[int, int] = {g: modes[0] for g in groups}

    sched_rng = np.random.Generator(
        np.random.PCG64(int(config.base_seed) ^ 0x9E3779B9)
    )

    best_loss = initial_loss
    accepted_steps: list[BatchStepRecord] = []
    loss_after_k: list[int] = [initial_loss]
    trajectory: list[TrajectoryEntry] = []

    candidate = model.clone()
    deadline = (
        time.monotonic() + float(config.time_budget_s)
        if config.time_budget_s is not None
        else None
    )

    for step in range(int(config.max_steps)):
        if deadline is not None and time.monotonic() >= deadline:
            break
        master_seed = (int(config.base_seed) + step) & 0xFFFFFFFF

        # 1. Select parameter group (~80% body / ~20% head)
        if len(groups) > 1:
            if GROUP_BODY in groups and GROUP_HEAD in groups:
                group = (
                    GROUP_BODY
                    if int(sched_rng.integers(0, 100)) < body_prob_pct
                    else GROUP_HEAD
                )
            else:
                group = groups[int(sched_rng.integers(0, len(groups)))]
        else:
            group = groups[0]

        # 2. Select perturbation mode via per-group adaptive tier/bandit scheduler
        active_mode = active_mode_by_group[group]
        if len(modes) > 1 and int(sched_rng.integers(0, 100)) < 15:
            others = [m for m in modes if m != active_mode]
            mode = others[int(sched_rng.integers(0, len(others)))]
            is_probe = True
        else:
            mode = active_mode
            is_probe = False

        gm = (group, mode)
        s = scale_by_gm[gm]
        g_max_scale = max_scale_by_group[group]
        loss_before = best_loss
        base_params = model.params

        # 3. Mini-Batch ES: K = 8 antithetic (+1 / -1) probes
        winners_list: list[tuple[int, int, int, int]] = []
        all_zero_delta = True
        best_probe_loss = -1

        for k in range(BATCH_K):
            rec_pos = BatchStepRecord(
                master_seed=master_seed,
                sign_mask=encode_sign_mask({k: 1}),
                scale=s,
                group=group,
                mode=mode,
            )
            loss_pos = _evaluate_candidate(candidate, base_params, rec_pos, eval_data)

            rec_neg = BatchStepRecord(
                master_seed=master_seed,
                sign_mask=encode_sign_mask({k: -1}),
                scale=s,
                group=group,
                mode=mode,
            )
            loss_neg = _evaluate_candidate(candidate, base_params, rec_neg, eval_data)

            if loss_pos != best_loss or loss_neg != best_loss:
                all_zero_delta = False

            if loss_pos <= loss_neg:
                sign_k = 1
                loss_k = loss_pos
            else:
                sign_k = -1
                loss_k = loss_neg

            if best_probe_loss < 0 or loss_k < best_probe_loss:
                best_probe_loss = loss_k

            if loss_k < best_loss:
                winners_list.append((best_loss - loss_k, k, sign_k, loss_k))

        # 4. Handle zero winners (reject with anti-truncation or 6-miss hysteresis)
        if not winners_list:
            if all_zero_delta:
                scale_by_gm[gm] = min(g_max_scale, s * 2)
                win[gm].append((0, 0))
                trajectory.append(
                    TrajectoryEntry(
                        step=step,
                        seed=master_seed,
                        group=group,
                        mode=mode,
                        scale=s,
                        winners=0,
                        sign_mask=0,
                        accepted=False,
                        loss_before=loss_before,
                        loss_after=best_loss,
                        best_loss=best_loss,
                        backtracked=False,
                        zero_delta=True,
                    )
                )
            else:
                if best_probe_loss > best_loss:
                    consec_overshoots[gm] += 1
                    if consec_overshoots[gm] >= overshoot_limit:
                        scale_by_gm[gm] = max(min_scale, s // 2)
                        consec_overshoots[gm] = 0
                win[gm].append((0, 0))
                trajectory.append(
                    TrajectoryEntry(
                        step=step,
                        seed=master_seed,
                        group=group,
                        mode=mode,
                        scale=s,
                        winners=0,
                        sign_mask=0,
                        accepted=False,
                        loss_before=loss_before,
                        loss_after=best_probe_loss,
                        best_loss=best_loss,
                        backtracked=False,
                        zero_delta=False,
                    )
                )
        else:
            # 5. Sort winners descending by delta_loss, keep top m <= max_winners
            winners_list.sort(key=lambda item: (-item[0], item[1]))
            top_winners = winners_list[:max_winners]
            m_count = len(top_winners)

            single_mask = encode_sign_mask({top_winners[0][1]: top_winners[0][2]})
            single_loss = top_winners[0][3]

            if m_count >= 2:
                combined_mask = encode_sign_mask(
                    {k_idx: sign_k for _, k_idx, sign_k, _ in top_winners}
                )
                rec_comb = BatchStepRecord(
                    master_seed=master_seed,
                    sign_mask=combined_mask,
                    scale=s,
                    group=group,
                    mode=mode,
                )
                comb_loss = _evaluate_candidate(candidate, base_params, rec_comb, eval_data)
                if comb_loss < single_loss:
                    best_mask = combined_mask
                    best_mask_loss = comb_loss
                    chosen_winners = m_count
                else:
                    best_mask = single_mask
                    best_mask_loss = single_loss
                    chosen_winners = 1
            else:
                best_mask = single_mask
                best_mask_loss = single_loss
                chosen_winners = 1

            # Line search: double probe up to group max_scale + midpoint on overshoot
            best_cand_rec = BatchStepRecord(
                master_seed=master_seed,
                sign_mask=best_mask,
                scale=s,
                group=group,
                mode=mode,
            )
            best_cand_loss = best_mask_loss
            backtracked = False

            s2 = min(g_max_scale, s * 2)
            if s2 > s:
                rec_s2 = BatchStepRecord(
                    master_seed=master_seed,
                    sign_mask=best_mask,
                    scale=s2,
                    group=group,
                    mode=mode,
                )
                loss_s2 = _evaluate_candidate(candidate, base_params, rec_s2, eval_data)
                if loss_s2 < best_cand_loss:
                    best_cand_rec = rec_s2
                    best_cand_loss = loss_s2
                else:
                    backtracked = True
                    if s >= 2:
                        s_mid = s + (s // 2)
                        if s < s_mid < s2:
                            rec_mid = BatchStepRecord(
                                master_seed=master_seed,
                                sign_mask=best_mask,
                                scale=s_mid,
                                group=group,
                                mode=mode,
                            )
                            loss_mid = _evaluate_candidate(
                                candidate, base_params, rec_mid, eval_data
                            )
                            if loss_mid < best_cand_loss:
                                best_cand_rec = rec_mid
                                best_cand_loss = loss_mid

            delta_loss = best_loss - best_cand_loss
            apply_batch_step(model, best_cand_rec)
            accepted_steps.append(best_cand_rec)
            best_loss = best_cand_loss
            loss_after_k.append(best_loss)
            scale_by_gm[gm] = best_cand_rec.scale
            consec_overshoots[gm] = 0
            win[gm].append((1, delta_loss))

            trajectory.append(
                TrajectoryEntry(
                    step=step,
                    seed=master_seed,
                    group=group,
                    mode=mode,
                    scale=best_cand_rec.scale,
                    winners=chosen_winners,
                    sign_mask=best_mask,
                    accepted=True,
                    loss_before=loss_before,
                    loss_after=best_cand_loss,
                    best_loss=best_loss,
                    backtracked=backtracked,
                    zero_delta=False,
                )
            )

        # Per-group adaptive tier step-down and reward-weighted bandit promotion
        if is_probe:
            len_p = len(win[gm])
            if len_p >= 3:
                sum_p = sum(d for _, d in win[gm])
                active_gm = (group, active_mode_by_group[group])
                len_a = len(win[active_gm])
                if len_a == 0:
                    if sum_p > 0:
                        active_mode_by_group[group] = mode
                else:
                    sum_a = sum(d for _, d in win[active_gm])
                    if sum_p * len_a > sum_a * len_p:
                        active_mode_by_group[group] = mode
        else:
            if (
                scale_by_gm[gm] == min_scale
                and len(win[gm]) >= 20
                and sum(h for h, _ in win[gm]) < 2
            ):
                cur_pos = modes.index(mode)
                if cur_pos + 1 < len(modes):
                    active_mode_by_group[group] = modes[cur_pos + 1]

    # 6. Post-search optimal integer MDL prefix commit:
    # Minimize loss_at_k * len(data) + k * BATCH_STEP_RECORD_BYTES * 8 * LOG_SCALE * len(eval_data)
    if config.mdl_guard and len(accepted_steps) > 0:
        data_len = len(data)
        step_cost = int(BATCH_STEP_RECORD_BYTES) * 8 * int(LOG_SCALE) * len(eval_data)
        best_k = 0
        best_mdl = loss_after_k[0] * data_len
        for k in range(1, len(accepted_steps) + 1):
            mdl_k = loss_after_k[k] * data_len + k * step_cost
            if mdl_k < best_mdl:
                best_mdl = mdl_k
                best_k = k

        if best_k < len(accepted_steps):
            model.params = {k_name: arr.copy() for k_name, arr in initial_params.items()}
            accepted_steps = accepted_steps[:best_k]
            for rec in accepted_steps:
                apply_batch_step(model, rec)
            best_loss = loss_after_k[best_k]

    return OptimizationResult(
        accepted_steps=accepted_steps,
        trajectory=trajectory,
        initial_loss=initial_loss,
        final_loss=best_loss,
    )


def export_trajectory_csv(trajectory: list[TrajectoryEntry], path: str) -> None:
    """Export optimization trajectory entries to a CSV file."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    fieldnames = [
        "step",
        "seed",
        "group",
        "mode",
        "scale",
        "winners",
        "sign_mask",
        "accepted",
        "loss_before",
        "loss_after",
        "best_loss",
        "backtracked",
        "zero_delta",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(fieldnames)
        for entry in trajectory:
            writer.writerow(
                [
                    entry.step,
                    entry.seed,
                    entry.group,
                    entry.mode,
                    entry.scale,
                    entry.winners,
                    entry.sign_mask,
                    entry.accepted,
                    entry.loss_before,
                    entry.loss_after,
                    entry.best_loss,
                    entry.backtracked,
                    entry.zero_delta,
                ]
            )
