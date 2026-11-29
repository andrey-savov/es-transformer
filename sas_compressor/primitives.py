"""Bit-exact integer fixed-point primitives for deterministic inference.

All runtime operations use strictly integer arithmetic (int64 accumulators,
int8 weights, floor division //, bit shifts, and math.isqrt). Zero
floating-point operations occur during inference. Static lookup tables
(EXP_LUT and LOG2_LUT) are computed once at import time using Python's
decimal.Decimal with precision >= 40.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import math

import numpy as np

# Fixed-point scale constants
Q7: int = 128
Q8: int = 256
Q12: int = 4096
Q14: int = 16384
PROB_BITS: int = 14
TOTAL_FREQ: int = 16384
LOG_SCALE: int = 4096

# EXP_LUT covers shifted non-negative Q8 inputs k in [0, EXP_LUT_MAX],
# representing exp(-k / Q8) scaled by EXP_OUT_SCALE = 1 << 24.
EXP_LUT_MAX: int = 4096  # -16.0 in Q8
EXP_OUT_SCALE: int = 1 << 24


def _build_exp_lut(act_q_bits: int = 8) -> np.ndarray:
    """Build static integer EXP_LUT via high-precision decimal.Decimal."""
    q_act = 1 << act_q_bits
    lut_max = 16 * q_act
    with localcontext() as ctx:
        ctx.prec = 50
        scale_in = Decimal(q_act)
        scale_out = Decimal(EXP_OUT_SCALE)
        lut = np.empty(lut_max + 1, dtype=np.int64)
        for k in range(lut_max + 1):
            val = ((-Decimal(k)) / scale_in).exp() * scale_out
            iv = int(val.to_integral_value(rounding=ROUND_HALF_EVEN))
            lut[k] = iv if iv >= 1 else 1
        return lut


def _build_log2_lut() -> np.ndarray:
    """Build static integer LOG2_LUT storing -log2(p / TOTAL_FREQ) * LOG_SCALE."""
    with localcontext() as ctx:
        ctx.prec = 50
        ln2 = Decimal(2).ln()
        ln_total = Decimal(TOTAL_FREQ).ln()
        log_scale = Decimal(LOG_SCALE)
        lut = np.empty(TOTAL_FREQ + 1, dtype=np.int64)
        # Index 0 is a finite sentinel (valid probabilities are always >= 1).
        lut[0] = (PROB_BITS + 1) * LOG_SCALE
        for p in range(1, TOTAL_FREQ + 1):
            # -log2(p / TOTAL_FREQ) = (ln(TOTAL_FREQ) - ln(p)) / ln(2)
            bits = (ln_total - Decimal(p).ln()) / ln2
            scaled = bits * log_scale
            lut[p] = int(scaled.to_integral_value(rounding=ROUND_HALF_EVEN))
        return lut


# Unigram prior quantization: uint8 u in [0, 255] maps to Q8 bias (u - 255) << 4,
# spanning [-4080, 0] (~[-15.94, 0.0] nats) with 0.0625-nat resolution.
PRIOR_BIAS_SHIFT: int = 4
PRIOR_Q8_STEP: int = 1 << PRIOR_BIAS_SHIFT  # 16


def _build_log_prior_lut() -> np.ndarray:
    """Build static uint8 LOG_PRIOR_LUT mapping scaled freq r in [0, TOTAL_FREQ] to uint8 prior.

    For r >= 1, computes round(255 + ln(r / TOTAL_FREQ) * Q8 / PRIOR_Q8_STEP)
    clamped to [1, 255] via high-precision decimal.Decimal (prec=50).
    Index 0 maps to 0 (unseen byte -> -4080 Q8 bias).
    """
    with localcontext() as ctx:
        ctx.prec = 50
        ln_total = Decimal(TOTAL_FREQ).ln()
        step_scale = Decimal(Q8) / Decimal(PRIOR_Q8_STEP)
        lut = np.empty(TOTAL_FREQ + 1, dtype=np.uint8)
        lut[0] = 0
        for r in range(1, TOTAL_FREQ + 1):
            rel_ln = Decimal(r).ln() - ln_total
            val = Decimal(255) + rel_ln * step_scale
            iv = int(val.to_integral_value(rounding=ROUND_HALF_EVEN))
            if iv < 1:
                iv = 1
            elif iv > 255:
                iv = 255
            lut[r] = iv
        return lut


EXP_LUT: np.ndarray = _build_exp_lut(8)
LOG2_LUT: np.ndarray = _build_log2_lut()
LOG_PRIOR_LUT: np.ndarray = _build_log_prior_lut()

_EXP_LUT_CACHE: dict[int, tuple[np.ndarray, int]] = {
    8: (EXP_LUT, EXP_LUT_MAX),
}


def get_exp_lut(act_q_bits: int = 8) -> tuple[np.ndarray, int]:
    """Return cached `(exp_lut, exp_lut_max)` for `act_q_bits` (zero floats)."""
    cached = _EXP_LUT_CACHE.get(act_q_bits)
    if cached is not None:
        return cached
    if act_q_bits < 4 or act_q_bits > 14:
        raise ValueError(f"act_q_bits must be in [4, 14], got {act_q_bits}")
    lut = _build_exp_lut(act_q_bits)
    lut_max = int(lut.shape[0]) - 1
    pair = (lut, lut_max)
    _EXP_LUT_CACHE[act_q_bits] = pair
    return pair


def compute_unigram_prior(data: bytes) -> np.ndarray:
    """Compute a 256-byte uint8 static unigram log-prior from `data` (zero floats).

    Returns:
        uint8 np.ndarray of shape (256,).
    """
    if len(data) == 0:
        return np.full(256, 255, dtype=np.uint8)
    counts = np.bincount(
        np.frombuffer(data, dtype=np.uint8), minlength=256
    ).astype(np.int64)
    max_count = int(np.max(counts))
    scaled = (counts * TOTAL_FREQ) // max_count
    # Ensure every observed byte gets index >= 1, while unseen bytes get 0.
    indices = np.where(counts > 0, np.maximum(1, scaled), 0)
    return LOG_PRIOR_LUT[indices].copy()


def decode_unigram_prior_bias(
    prior_u8: np.ndarray, act_q_bits: int = 8
) -> np.ndarray:
    """Decode a (256,) uint8 unigram prior into Q_{act_q_bits} int64 logit biases (zero floats)."""
    arr = np.asarray(prior_u8, dtype=np.int64)
    if arr.shape != (256,):
        raise ValueError(f"prior_u8 must have shape (256,), got {arr.shape}")
    shift = PRIOR_BIAS_SHIFT + (act_q_bits - 8)
    if shift >= 0:
        return (arr - 255) << shift
    return (arr - 255) >> (-shift)


def deterministic_softmax(
    logits: np.ndarray, act_q_bits: int = 8
) -> np.ndarray:
    """Integer-only softmax mapping Q_{act_q_bits} int64 logits to exact TOTAL_FREQ probs.

    Args:
        logits: 1D (V,) or 2D (T, V) (or general (..., V)) integer array.
        act_q_bits: fractional bit resolution of `logits` (default 8 = Q8).

    Returns:
        int64 array of the same shape where every entry >= 1 and the sum
        along the last axis equals TOTAL_FREQ (16384) exactly.
    """
    arr = np.asarray(logits, dtype=np.int64)
    if arr.ndim < 1:
        raise ValueError("logits must have at least 1 dimension")
    orig_shape = arr.shape
    v = orig_shape[-1]
    if v < 1 or v > TOTAL_FREQ:
        raise ValueError(f"vocab dimension {v} must be in [1, {TOTAL_FREQ}]")

    exp_lut, exp_lut_max = get_exp_lut(act_q_bits)
    flat = arr.reshape(-1, v)
    n_rows = flat.shape[0]

    max_logits = np.max(flat, axis=-1, keepdims=True)
    # Subtract max_logits; clip to [0, exp_lut_max] for safe LUT indexing.
    shifted = max_logits - flat
    np.clip(shifted, 0, exp_lut_max, out=shifted)
    probs = exp_lut[shifted]  # fresh int64 copy, shape (n_rows, v), all >= 1

    weight_sum = np.sum(probs, axis=-1, keepdims=True, dtype=np.int64)
    remaining = TOTAL_FREQ - v

    # In-place base allocation: every symbol gets at least 1, plus floor share.
    probs *= remaining
    probs //= weight_sum
    probs += 1

    deficit = TOTAL_FREQ - np.sum(probs, axis=-1, dtype=np.int64)
    if np.any(deficit > 0):
        # Deterministic O(V) remainder assignment to argmax logit (first index on ties).
        top_idx = np.argmax(flat, axis=-1)
        rows = np.arange(n_rows, dtype=np.int64)
        probs[rows, top_idx] += deficit

    return probs.reshape(orig_shape)


def probs_to_cdf(probs: np.ndarray) -> np.ndarray:
    """Convert integer probabilities (each >= 1, sum == TOTAL_FREQ) to CDF.

    Args:
        probs: int64 array of shape (..., V).

    Returns:
        int64 CDF array of shape (..., V + 1) with cdf[..., 0] == 0,
        cdf[..., -1] == TOTAL_FREQ, strictly increasing along the last axis.
    """
    arr = np.asarray(probs, dtype=np.int64)
    if arr.ndim < 1:
        raise ValueError("probs must have at least 1 dimension")
    if np.any(arr < 1):
        raise ValueError("All probabilities must be >= 1")
    sums = np.sum(arr, axis=-1, dtype=np.int64)
    if np.any(sums != TOTAL_FREQ):
        raise ValueError(f"Probabilities must sum to {TOTAL_FREQ}")

    cdf = np.zeros(arr.shape[:-1] + (arr.shape[-1] + 1,), dtype=np.int64)
    np.cumsum(arr, axis=-1, out=cdf[..., 1:])
    return cdf


def int_rmsnorm(
    x: np.ndarray, gamma: np.ndarray | None = None, act_q_bits: int = 8
) -> np.ndarray:
    """Exact integer RMSNorm using Python's math.isqrt.

    Normalizes along the last axis to Q_{act_q_bits} scale (default Q8=256),
    optionally multiplied by gamma (in Q7 scale, 128 == 1.0).
    """
    arr = np.asarray(x, dtype=np.int64)
    if arr.ndim < 1:
        raise ValueError("x must have at least 1 dimension")
    orig_shape = arr.shape
    d = orig_shape[-1]
    if d < 1:
        raise ValueError("last dimension must be >= 1")

    q_act = 1 << act_q_bits
    flat = arr.reshape(-1, d)
    sum_sq = np.sum(flat * flat, axis=-1, dtype=np.int64)
    mean_sq_plus_1 = (sum_sq // d + 1).tolist()
    rms = np.array([math.isqrt(v) for v in mean_sq_plus_1], dtype=np.int64)
    normed = (flat * q_act) // rms[:, None]

    if gamma is not None:
        g = np.asarray(gamma, dtype=np.int64)
        normed = (normed * g) // Q7

    return normed.reshape(orig_shape)


def int_linear(
    x: np.ndarray,
    w: np.ndarray,
    bias: np.ndarray | None = None,
    weight_q_bits: int = 7,
    bias_shift: int = 0,
) -> np.ndarray:
    """Exact int64 matrix multiply with math.isqrt fan-in scaling.

    Uses a provably overflow-safe `int32` fast-path via `np.einsum` whenever
    `weight_q_bits == 7` and `max(|x|) * max(|w|) * d_in < 2**31`, falling back
    to `int64` otherwise. 100% bit-identical to `(x_i64 @ w_i64) // scale` with
    zero floats.
    """
    x_arr = np.asarray(x)
    w_arr = np.asarray(w)
    if w_arr.ndim != 2:
        raise ValueError("w must be 2D (d_in, d_out)")
    d_in, d_out = w_arr.shape
    if d_in < 1:
        raise ValueError("d_in must be >= 1")

    q_w = 1 << weight_q_bits
    scale = math.isqrt(d_in * q_w * q_w)
    orig_prefix = x_arr.shape[:-1]
    x_2d = x_arr.reshape(-1, d_in)

    use_i32 = False
    if weight_q_bits == 7 and x_2d.size > 0 and w_arr.size > 0:
        if w_arr.dtype == np.int8:
            w_abs_max = 128
        else:
            w_min = int(w_arr.min())
            w_max = int(w_arr.max())
            w_abs_max = -w_min if -w_min > w_max else w_max
        x_min = int(x_2d.min())
        x_max = int(x_2d.max())
        x_abs_max = -x_min if -x_min > x_max else x_max
        if (
            x_abs_max < 2147483648
            and w_abs_max < 2147483648
            and x_abs_max * w_abs_max * d_in < 2147483648
        ):
            use_i32 = True

    if use_i32:
        prod = np.einsum(
            "ij,jk->ik",
            x_2d.astype(np.int32, copy=False),
            w_arr.astype(np.int32, copy=False),
        )
        out = (prod // np.int32(scale)).astype(np.int64)
    else:
        prod = np.einsum(
            "ij,jk->ik",
            x_2d.astype(np.int64, copy=False),
            w_arr.astype(np.int64, copy=False),
        )
        out = prod // scale

    out = out.reshape(orig_prefix + (d_out,))
    if bias is not None:
        b_arr = np.asarray(bias, dtype=np.int64)
        if bias_shift > 0:
            b_arr = b_arr >> bias_shift
        elif bias_shift < 0:
            b_arr = b_arr << (-bias_shift)
        out = out + b_arr
    return out


def fixed_point_nll_bits(probs: np.ndarray, targets: np.ndarray) -> int:
    """Exact fixed-point negative log-likelihood in scaled bits (LOG_SCALE=4096).

    Args:
        probs: int64 array of shape (N, V) or (V,).
        targets: integer target indices of shape (N,) or scalar.

    Returns:
        Exact Python int sum of LOG2_LUT[probs[i, targets[i]]].
    """
    p_arr = np.asarray(probs, dtype=np.int64)
    t_arr = np.asarray(targets, dtype=np.int64)
    if t_arr.size == 0:
        return 0
    if p_arr.ndim == 1:
        return int(LOG2_LUT[int(p_arr[int(t_arr.item())])])
    if p_arr.ndim != 2 or t_arr.ndim != 1 or p_arr.shape[0] != t_arr.shape[0]:
        raise ValueError("Expected probs (N, V) and targets (N,)")
    selected = p_arr[np.arange(t_arr.shape[0], dtype=np.int64), t_arr]
    return int(np.sum(LOG2_LUT[selected], dtype=np.int64))
