"""Integer-only He & Hofmann (ICLR 2024) SAS-P Transformer model (v5).

Implements a 2-layer Simplified Transformer Block (SAS-P) with:
- True outer residual on un-normalized `x`, single `int_rmsnorm(x)` per block
  (`gamma=None`), no `W_V`, no `W_O`, no biases.
- Shaped causal self-attention with causal uniform centering:
  `A_delta = (beta * A_q12 - gamma * C_q12) >> 8` (`beta=256, gamma=256`),
  which is exact 0 when `Q @ K.T == 0`.
- Parallel ReLU MLP sub-block with fixed Q8 residual weight `beta_ff = 32`.
- Untied `lm_head` (`(d_model, vocab_size)`) with full Q8 logit resolution
  (`out_scale = 256`, no attenuation) + optional static 256-byte unigram prior.
- Split parameter groups: `body_matrix_names()` (9 matrices) and
  `head_matrix_names()` (2 matrices: `wte`, `lm_head`).
- 100% integer fixed-point forward pass (int8 weights in [-127, 127],
  int64 accumulators, math.isqrt scaling, static EXP_LUT softmax), with
  bit-identical batched block inference and exact integer KV-cache decoding.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .perturbations import weight_precision_spec
from .primitives import (
    EXP_LUT,
    EXP_LUT_MAX,
    Q8,
    Q12,
    TOTAL_FREQ,
    decode_unigram_prior_bias,
    deterministic_softmax,
    fixed_point_nll_bits,
    get_exp_lut,
    int_linear,
    int_rmsnorm,
    probs_to_cdf,
)

# Safe activation clamp to prevent int64 overflow under extreme int8 weights.
_ACT_CLIP: int = 1 << 20
# Fixed Q8 shaping constants for true-outer-residual SAS-P attention & MLP.
_ATTN_BETA: int = 256
_ATTN_GAMMA: int = 256
_BETA_FF: int = 128  # 128/256 = 0.5 in Q8
# Super-batch size (in blocks) for memory-bounded evaluate_sequence_loss.
_EVAL_BATCH_BLOCKS: int = 1024

# Cached (causal_mask_4d, c_q12_4d) tables keyed by seq_len.
_CAUSAL_ATTN_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _get_causal_attn_tables(seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached `(causal_mask_4d, c_q12_4d)` for `seq_len` (zero floats)."""
    cached = _CAUSAL_ATTN_CACHE.get(seq_len)
    if cached is not None:
        return cached
    causal_mask = np.tril(np.ones((seq_len, seq_len), dtype=bool))
    row_lens = np.arange(1, seq_len + 1, dtype=np.int64)[:, None]
    c_q12 = np.where(causal_mask, Q12 // row_lens, np.int64(0))[None, None, :, :]
    mask_4d = causal_mask[None, None, :, :]
    cached = (mask_4d, c_q12)
    _CAUSAL_ATTN_CACHE[seq_len] = cached
    return cached


@dataclass
class _EvalChunkCache:
    """Cached base-model activations for one super-batch of blocks."""

    blocks: np.ndarray
    targets: np.ndarray
    x0: np.ndarray
    h_norm: list[np.ndarray]
    q_heads: list[np.ndarray]
    k_heads: list[np.ndarray]
    v_heads: list[np.ndarray]
    attn_concat: list[np.ndarray]
    attn_delta: list[np.ndarray]
    mlp_hidden: list[np.ndarray]
    mlp_out: list[np.ndarray]
    x_out: list[np.ndarray]
    h_final: np.ndarray


@dataclass
class EvalCache:
    """Bit-exact cached forward-pass state for `evaluate_sequence_loss`."""

    chunks: list[_EvalChunkCache]
    base_loss: int


@dataclass(frozen=True)
class SASPConfig:
    vocab_size: int = 256
    d_model: int = 32
    n_heads: int = 2
    d_ff: int = 64
    n_layers: int = 2
    context_len: int = 32
    init_seed: int = 42
    use_wv_wo: bool = False
    use_biases: bool = False
    weight_bits: int = 8
    act_q_bits: int = 8


class SASPModel:
    """Deterministic integer-only SAS-P Transformer for byte prediction."""

    def __init__(self, config: SASPConfig | None = None) -> None:
        self.config: SASPConfig = config if config is not None else SASPConfig()
        cfg = self.config
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if cfg.vocab_size < 1 or cfg.vocab_size > TOTAL_FREQ:
            raise ValueError(f"vocab_size must be in [1, {TOTAL_FREQ}]")
        if cfg.context_len < 1:
            raise ValueError("context_len must be >= 1")

        _, weight_q_bits, _ = weight_precision_spec(cfg.weight_bits)
        get_exp_lut(cfg.act_q_bits)
        self._weight_q_bits: int = weight_q_bits
        self._act_q_bits: int = int(cfg.act_q_bits)
        self._bias_shift: int = (weight_q_bits - 7) - (self._act_q_bits - 8)
        self._embed_shift: int = self._act_q_bits - weight_q_bits
        self._mlp_clip: int = 1 << (self._act_q_bits + 4)

        rng = np.random.Generator(np.random.PCG64(cfg.init_seed))
        self.params: dict[str, np.ndarray] = self._init_params(rng, cfg)
        self.out_scale: np.int64 = np.int64(1 << self._act_q_bits)
        self.unigram_prior: np.ndarray | None = None
        self.unigram_bias: np.ndarray | None = None

    @staticmethod
    def _init_params(
        rng: np.random.Generator, cfg: SASPConfig
    ) -> dict[str, np.ndarray]:
        w_dtype, weight_q_bits, clip_max = weight_precision_spec(cfg.weight_bits)
        q_shift = weight_q_bits - 7

        def rand_w(shape: tuple[int, ...], bound: int) -> np.ndarray:
            if cfg.weight_bits == 8:
                arr = rng.integers(-bound, bound + 1, size=shape, dtype=np.int16)
                return np.clip(arr, -127, 127).astype(np.int8)
            arr = rng.integers(-bound, bound + 1, size=shape, dtype=np.int64) << q_shift
            return np.clip(arr, -clip_max, clip_max).astype(w_dtype)

        params: dict[str, np.ndarray] = {
            "wte": rand_w((cfg.vocab_size, cfg.d_model), 32),
            "wpe": rand_w((cfg.context_len, cfg.d_model), 16),
        }
        for layer in range(cfg.n_layers):
            p = f"layer{layer}"
            params[f"{p}_w_q"] = rand_w((cfg.d_model, cfg.d_model), 8)
            params[f"{p}_w_k"] = rand_w((cfg.d_model, cfg.d_model), 8)
            if cfg.use_wv_wo:
                params[f"{p}_w_v"] = rand_w((cfg.d_model, cfg.d_model), 8)
                params[f"{p}_w_o"] = rand_w((cfg.d_model, cfg.d_model), 8)
            params[f"{p}_w_ff1"] = rand_w((cfg.d_model, cfg.d_ff), 8)
            params[f"{p}_w_ff2"] = rand_w((cfg.d_ff, cfg.d_model), 8)
            if cfg.use_biases:
                params[f"{p}_b_q"] = np.zeros((cfg.d_model,), dtype=w_dtype)
                params[f"{p}_b_k"] = np.zeros((cfg.d_model,), dtype=w_dtype)
                if cfg.use_wv_wo:
                    params[f"{p}_b_v"] = np.zeros((cfg.d_model,), dtype=w_dtype)
                    params[f"{p}_b_o"] = np.zeros((cfg.d_model,), dtype=w_dtype)
                params[f"{p}_b_ff1"] = np.zeros((cfg.d_ff,), dtype=w_dtype)
                params[f"{p}_b_ff2"] = np.zeros((cfg.d_model,), dtype=w_dtype)

        params["lm_head"] = rand_w((cfg.d_model, cfg.vocab_size), 1)
        if cfg.use_biases:
            params["b_lm_head"] = np.zeros((cfg.vocab_size,), dtype=w_dtype)
        return params

    def _linear(
        self, x: np.ndarray, w: np.ndarray, bias: np.ndarray | None = None
    ) -> np.ndarray:
        """Precision-aware integer linear projection."""
        return int_linear(
            x,
            w,
            bias=bias,
            weight_q_bits=self._weight_q_bits,
            bias_shift=self._bias_shift,
        )

    def _rmsnorm(self, x: np.ndarray) -> np.ndarray:
        """Precision-aware integer RMSNorm."""
        return int_rmsnorm(x, act_q_bits=self._act_q_bits)

    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        """Precision-aware integer softmax."""
        return deterministic_softmax(logits, act_q_bits=self._act_q_bits)

    def _scale_embed(self, arr: np.ndarray) -> np.ndarray:
        """Shift summed embeddings from weight_q_bits to act_q_bits."""
        s = self._embed_shift
        if s > 0:
            return arr << s
        if s < 0:
            return arr >> (-s)
        return arr

    def _bias(self, key: str) -> np.ndarray | None:
        """Return int8 bias vector `key` when `use_biases=True`, else None."""
        if not self.config.use_biases:
            return None
        return self.params[key]

    def body_matrix_names(self) -> list[str]:
        """Return ordered names of body matrices (wpe + per-layer attention & MLP params)."""
        cfg = self.config
        names: list[str] = ["wpe"]
        for layer in range(cfg.n_layers):
            p = f"layer{layer}"
            names.extend([f"{p}_w_q", f"{p}_w_k"])
            if cfg.use_wv_wo:
                names.extend([f"{p}_w_v", f"{p}_w_o"])
            names.extend([f"{p}_w_ff1", f"{p}_w_ff2"])
            if cfg.use_biases:
                names.extend([f"{p}_b_q", f"{p}_b_k"])
                if cfg.use_wv_wo:
                    names.extend([f"{p}_b_v", f"{p}_b_o"])
                names.extend([f"{p}_b_ff1", f"{p}_b_ff2"])
        return names

    def body_matrices(self) -> list[np.ndarray]:
        """Return body parameter tensors in `body_matrix_names()` order."""
        return [self.params[k] for k in self.body_matrix_names()]

    def head_matrix_names(self) -> list[str]:
        """Return ordered names of head matrices (`wte`, `lm_head`, and optional `b_lm_head`)."""
        if self.config.use_biases:
            return ["wte", "lm_head", "b_lm_head"]
        return ["wte", "lm_head"]

    def head_matrices(self) -> list[np.ndarray]:
        """Return head parameter tensors in `head_matrix_names()` order."""
        return [self.params[k] for k in self.head_matrix_names()]

    def set_unigram_prior(self, prior_u8: np.ndarray | None) -> None:
        """Attach or clear a 256-byte uint8 static unigram prior."""
        if prior_u8 is None:
            self.unigram_prior = None
            self.unigram_bias = None
            return
        arr = np.asarray(prior_u8, dtype=np.uint8)
        if arr.shape != (self.config.vocab_size,):
            raise ValueError(
                f"prior_u8 must have shape ({self.config.vocab_size},), got {arr.shape}"
            )
        self.unigram_prior = arr.copy()
        self.unigram_bias = decode_unigram_prior_bias(
            self.unigram_prior, act_q_bits=self._act_q_bits
        )

    def clone(self) -> SASPModel:
        """Return a deep copy of this model with identical weights and prior."""
        cloned = SASPModel.__new__(SASPModel)
        cloned.config = self.config
        cloned._weight_q_bits = self._weight_q_bits
        cloned._act_q_bits = self._act_q_bits
        cloned._bias_shift = self._bias_shift
        cloned._embed_shift = self._embed_shift
        cloned._mlp_clip = self._mlp_clip
        cloned.params = {k: v.copy() for k, v in self.params.items()}
        cloned.out_scale = self.out_scale
        cloned.unigram_prior = (
            None if self.unigram_prior is None else self.unigram_prior.copy()
        )
        cloned.unigram_bias = (
            None if self.unigram_bias is None else self.unigram_bias.copy()
        )
        return cloned

    def _shaped_causal_attention(
        self,
        h_norm: np.ndarray,
        layer: int,
        last_only: bool = False,
        cached_q: np.ndarray | None = None,
        cached_k: np.ndarray | None = None,
        cached_v: np.ndarray | None = None,
    ) -> np.ndarray:
        """Shaped causal self-attention with uniform centering (no W_V / W_O).

        Computes `A_delta = (beta * A_q12 - gamma * C_q12) >> 8` and
        `head_out = (A_delta @ V_h) >> 12` where `V_h = h_norm` split by head.
        """
        cfg = self.config
        p = f"layer{layer}"
        b_size, seq_len, d_model = h_norm.shape
        n_heads = cfg.n_heads
        d_h = d_model // n_heads
        q_act = 1 << self._act_q_bits
        attn_scale = math.isqrt(d_h * q_act * q_act)
        exp_lut, exp_lut_max = get_exp_lut(self._act_q_bits)

        if cached_k is None:
            k_all = self._linear(
                h_norm, self.params[f"{p}_w_k"], bias=self._bias(f"{p}_b_k")
            )
            k_heads = k_all.reshape(b_size, seq_len, n_heads, d_h).transpose(0, 2, 1, 3)
        else:
            k_heads = cached_k

        if cached_v is None:
            if cfg.use_wv_wo:
                v_all = self._linear(
                    h_norm, self.params[f"{p}_w_v"], bias=self._bias(f"{p}_b_v")
                )
            else:
                v_all = h_norm
            v_heads = v_all.reshape(b_size, seq_len, n_heads, d_h).transpose(0, 2, 1, 3)
        else:
            v_heads = cached_v

        if last_only:
            q_last = self._linear(
                h_norm[:, -1:, :], self.params[f"{p}_w_q"], bias=self._bias(f"{p}_b_q")
            )
            q_heads = q_last.reshape(b_size, 1, n_heads, d_h).transpose(0, 2, 1, 3)
            # scores: (B, H, 1, T)
            scores = np.matmul(q_heads, k_heads.transpose(0, 1, 3, 2)) // attn_scale
            max_s = np.max(scores, axis=-1, keepdims=True)
            shifted = max_s - scores
            np.clip(shifted, 0, exp_lut_max, out=shifted)
            weights = exp_lut[shifted]
            w_sum = np.sum(weights, axis=-1, keepdims=True, dtype=np.int64)
            a_q12 = (weights * Q12) // w_sum  # (B, H, 1, T)
            c_q12 = Q12 // seq_len
            a_delta = (_ATTN_BETA * a_q12 - _ATTN_GAMMA * c_q12) >> 8
            attn_concat = (
                (np.matmul(a_delta, v_heads) >> 12)
                .transpose(0, 2, 1, 3)
                .reshape(b_size, 1, d_model)
            )
            if cfg.use_wv_wo:
                return self._linear(
                    attn_concat, self.params[f"{p}_w_o"], bias=self._bias(f"{p}_b_o")
                )
            return attn_concat

        if cached_q is None:
            q_all = self._linear(
                h_norm, self.params[f"{p}_w_q"], bias=self._bias(f"{p}_b_q")
            )
            q_heads = q_all.reshape(b_size, seq_len, n_heads, d_h).transpose(0, 2, 1, 3)
        else:
            q_heads = cached_q

        # scores: (B, H, T, T)
        scores = np.matmul(q_heads, k_heads.transpose(0, 1, 3, 2)) // attn_scale

        # Causal mask: future positions (j > i) are strictly excluded.
        mask_4d, c_q12 = _get_causal_attn_tables(seq_len)
        neg_inf = np.int64(-(1 << 50))
        masked_scores = np.where(mask_4d, scores, neg_inf)
        max_s = np.max(masked_scores, axis=-1, keepdims=True)
        shifted = max_s - masked_scores
        np.clip(shifted, 0, exp_lut_max, out=shifted)
        weights = np.where(mask_4d, exp_lut[shifted], np.int64(0))
        w_sum = np.sum(weights, axis=-1, keepdims=True, dtype=np.int64)
        a_q12 = (weights * Q12) // w_sum  # (B, H, T, T)

        a_delta = (_ATTN_BETA * a_q12 - _ATTN_GAMMA * c_q12) >> 8
        attn_concat = (
            (np.matmul(a_delta, v_heads) >> 12)
            .transpose(0, 2, 1, 3)
            .reshape(b_size, seq_len, d_model)
        )
        if cfg.use_wv_wo:
            return self._linear(
                attn_concat, self.params[f"{p}_w_o"], bias=self._bias(f"{p}_b_o")
            )
        return attn_concat

    def _parallel_mlp(self, h_norm: np.ndarray, layer: int) -> np.ndarray:
        """Parallel ReLU MLP sub-block (with optional biases)."""
        p = f"layer{layer}"
        hidden = self._linear(
            h_norm, self.params[f"{p}_w_ff1"], bias=self._bias(f"{p}_b_ff1")
        )
        np.maximum(hidden, 0, out=hidden)
        if self._weight_q_bits > 7:
            np.minimum(hidden, self._mlp_clip, out=hidden)
        return self._linear(
            hidden, self.params[f"{p}_w_ff2"], bias=self._bias(f"{p}_b_ff2")
        )

    def _forward_hidden(self, x: np.ndarray, last_only: bool = False) -> np.ndarray:
        """Run all SAS-P layers and untied lm_head on initial residual state (B, T, d_model)."""
        cfg = self.config
        for layer in range(cfg.n_layers):
            is_last_layer = layer == cfg.n_layers - 1
            h_norm = self._rmsnorm(x)
            if last_only and is_last_layer:
                attn_delta = self._shaped_causal_attention(h_norm, layer, last_only=True)
                mlp_out = self._parallel_mlp(h_norm[:, -1:, :], layer)
                x = x[:, -1:, :] + attn_delta + ((_BETA_FF * mlp_out) >> 8)
            else:
                attn_delta = self._shaped_causal_attention(h_norm, layer, last_only=False)
                mlp_out = self._parallel_mlp(h_norm, layer)
                x = x + attn_delta + ((_BETA_FF * mlp_out) >> 8)
            np.clip(x, -_ACT_CLIP, _ACT_CLIP, out=x)

        h_final = self._rmsnorm(x)
        logits = self._linear(
            h_final, self.params["lm_head"], bias=self._bias("b_lm_head")
        )
        if self.unigram_bias is not None:
            logits = logits + self.unigram_bias
        return logits

    def _embed_tokens_batch(self, tokens_batch: np.ndarray) -> np.ndarray:
        """Embed (B, T) token indices into initial Q_{act_q_bits} int64 residual state."""
        seq_len = tokens_batch.shape[1]
        tok = self.params["wte"][tokens_batch].astype(np.int64)
        pos = self.params["wpe"][:seq_len].astype(np.int64)[None, :, :]
        return self._scale_embed(tok + pos)

    def _embed_bos_prefixed_batch(self, blocks: np.ndarray) -> np.ndarray:
        """Build (B, L, d_model) embeddings for block prediction: [BOS=wpe[0], b_0, ..., b_{L-2}]."""
        b_size, seq_len = blocks.shape
        d_model = self.config.d_model
        x0 = np.empty((b_size, seq_len, d_model), dtype=np.int64)
        bos0 = self._scale_embed(self.params["wpe"][0].astype(np.int64))
        x0[:, 0, :] = bos0
        if seq_len > 1:
            tok = self.params["wte"][blocks[:, : seq_len - 1]].astype(np.int64)
            pos = self.params["wpe"][1:seq_len].astype(np.int64)[None, :, :]
            x0[:, 1:, :] = self._scale_embed(tok + pos)
        return x0

    def forward_logits(self, tokens: np.ndarray) -> np.ndarray:
        """Compute (T, vocab_size) int64 logits for a 1D token array (1 <= T <= context_len)."""
        tok = np.asarray(tokens, dtype=np.int64)
        if tok.ndim != 1:
            raise ValueError("tokens must be a 1D integer array")
        seq_len = tok.shape[0]
        if seq_len < 1 or seq_len > self.config.context_len:
            raise ValueError(
                f"tokens length {seq_len} must be in [1, {self.config.context_len}]"
            )
        x0 = self._embed_tokens_batch(tok[None, :])
        return self._forward_hidden(x0, last_only=False)[0]

    def predict_probs(self, tokens: np.ndarray) -> np.ndarray:
        """Compute (T, vocab_size) int64 probabilities summing to TOTAL_FREQ."""
        logits = self.forward_logits(tokens)
        return self._softmax(logits)

    def predict_block_probs_batch(self, blocks: np.ndarray) -> np.ndarray:
        """Compute (B, L, vocab_size) int64 probs for non-overlapping blocks.

        Position 0 predicts blocks[:, 0] from BOS (wpe[0]); position t predicts
        blocks[:, t] from [BOS, blocks[:, 0], ..., blocks[:, t-1]].
        """
        arr = np.asarray(blocks, dtype=np.int64)
        if arr.ndim != 2:
            raise ValueError("blocks must be a 2D integer array of shape (B, L)")
        b_size, seq_len = arr.shape
        if seq_len < 1 or seq_len > self.config.context_len:
            raise ValueError(
                f"block length {seq_len} must be in [1, {self.config.context_len}]"
            )
        if b_size == 0:
            return np.empty((0, seq_len, self.config.vocab_size), dtype=np.int64)
        x0 = self._embed_bos_prefixed_batch(arr)
        logits = self._forward_hidden(x0, last_only=False)
        return self._softmax(logits)

    def init_kv_cache(self, batch_size: int) -> list[dict[str, np.ndarray]]:
        """Allocate integer KV-cache buffers for batched step-by-step decoding."""
        if batch_size < 0:
            raise ValueError("batch_size must be >= 0")
        cfg = self.config
        d_h = cfg.d_model // cfg.n_heads
        return [
            {
                "k": np.empty(
                    (batch_size, cfg.n_heads, cfg.context_len, d_h), dtype=np.int64
                ),
                "v": np.empty(
                    (batch_size, cfg.n_heads, cfg.context_len, d_h), dtype=np.int64
                ),
            }
            for _ in range(cfg.n_layers)
        ]

    def step_probs_batch(
        self,
        prev_tokens: np.ndarray | None,
        pos: int,
        kv_cache: list[dict[str, np.ndarray]],
    ) -> np.ndarray:
        """Compute (B, vocab_size) int64 probs at `pos` using exact integer KV-cache.

        100% bit-identical to `predict_block_probs_batch(blocks)[:, pos, :]`.
        """
        cfg = self.config
        if pos < 0 or pos >= cfg.context_len:
            raise ValueError(f"pos {pos} must be in [0, {cfg.context_len - 1}]")
        b_size = kv_cache[0]["k"].shape[0]
        if b_size == 0:
            return np.empty((0, cfg.vocab_size), dtype=np.int64)

        d_model = cfg.d_model
        n_heads = cfg.n_heads
        d_h = d_model // n_heads
        q_act = 1 << self._act_q_bits
        attn_scale = math.isqrt(d_h * q_act * q_act)
        exp_lut, exp_lut_max = get_exp_lut(self._act_q_bits)
        c_q12 = Q12 // (pos + 1)

        pos_vec = self.params["wpe"][pos].astype(np.int64)
        if pos == 0:
            bos0 = self._scale_embed(pos_vec)
            x = np.broadcast_to(bos0[None, :], (b_size, d_model)).copy()
        else:
            if prev_tokens is None:
                raise ValueError("prev_tokens must be provided when pos > 0")
            pt = np.asarray(prev_tokens, dtype=np.int64)
            if pt.shape != (b_size,):
                raise ValueError(
                    f"prev_tokens shape {pt.shape} does not match batch_size {b_size}"
                )
            x = self._scale_embed(
                self.params["wte"][pt].astype(np.int64) + pos_vec[None, :]
            )

        for layer in range(cfg.n_layers):
            p = f"layer{layer}"
            h_norm = self._rmsnorm(x)  # (B, d_model)

            q_t = self._linear(
                h_norm, self.params[f"{p}_w_q"], bias=self._bias(f"{p}_b_q")
            ).reshape(b_size, n_heads, 1, d_h)
            k_t = self._linear(
                h_norm, self.params[f"{p}_w_k"], bias=self._bias(f"{p}_b_k")
            ).reshape(b_size, n_heads, 1, d_h)
            if cfg.use_wv_wo:
                v_raw = self._linear(
                    h_norm, self.params[f"{p}_w_v"], bias=self._bias(f"{p}_b_v")
                )
            else:
                v_raw = h_norm
            v_t = v_raw.reshape(b_size, n_heads, 1, d_h)

            cache_l = kv_cache[layer]
            cache_l["k"][:, :, pos : pos + 1, :] = k_t
            cache_l["v"][:, :, pos : pos + 1, :] = v_t

            k_seq = cache_l["k"][:, :, : pos + 1, :]  # (B, H, pos+1, d_h)
            v_seq = cache_l["v"][:, :, : pos + 1, :]  # (B, H, pos+1, d_h)

            scores = np.matmul(q_t, k_seq.transpose(0, 1, 3, 2)) // attn_scale
            max_s = np.max(scores, axis=-1, keepdims=True)
            shifted = max_s - scores
            np.clip(shifted, 0, exp_lut_max, out=shifted)
            weights = exp_lut[shifted]
            w_sum = np.sum(weights, axis=-1, keepdims=True, dtype=np.int64)
            a_q12 = (weights * Q12) // w_sum  # (B, H, 1, pos+1)
            a_delta = (_ATTN_BETA * a_q12 - _ATTN_GAMMA * c_q12) >> 8
            attn_concat = (np.matmul(a_delta, v_seq) >> 12).reshape(b_size, d_model)
            if cfg.use_wv_wo:
                attn_delta = self._linear(
                    attn_concat, self.params[f"{p}_w_o"], bias=self._bias(f"{p}_b_o")
                )
            else:
                attn_delta = attn_concat

            mlp_out = self._parallel_mlp(h_norm, layer)
            x = x + attn_delta + ((_BETA_FF * mlp_out) >> 8)
            np.clip(x, -_ACT_CLIP, _ACT_CLIP, out=x)

        h_final = self._rmsnorm(x)
        logits = self._linear(
            h_final, self.params["lm_head"], bias=self._bias("b_lm_head")
        )
        if self.unigram_bias is not None:
            logits = logits + self.unigram_bias
        return self._softmax(logits)

    def predict_next_cdf(self, context_tokens: np.ndarray) -> np.ndarray:
        """Predict next-byte (vocab_size + 1,) int64 CDF given 1D context tokens.

        Uses BOS-prefixed context matching `predict_block_probs_batch` and
        `step_probs_batch`.
        """
        ctx = np.asarray(context_tokens, dtype=np.int64)
        if ctx.ndim != 1:
            raise ValueError("context_tokens must be a 1D integer array")
        max_ctx = self.config.context_len - 1
        if ctx.size > max_ctx:
            ctx = ctx[-max_ctx:] if max_ctx > 0 else ctx[:0]

        seq_len = ctx.size + 1
        d_model = self.config.d_model
        x0 = np.empty((1, seq_len, d_model), dtype=np.int64)
        x0[0, 0, :] = self._scale_embed(self.params["wpe"][0].astype(np.int64))
        if ctx.size > 0:
            tok = self.params["wte"][ctx].astype(np.int64)
            pos = self.params["wpe"][1:seq_len].astype(np.int64)
            x0[0, 1:, :] = self._scale_embed(tok + pos)

        logits = self._forward_hidden(x0, last_only=True)[0, 0]
        probs = self._softmax(logits)
        return probs_to_cdf(probs)

    def evaluate_sequence_loss(self, data: bytes) -> tuple[int, np.ndarray]:
        """Evaluate autoregressive next-byte prediction over `data` in non-overlapping blocks.

        Produces bit-identical per-byte probabilities to running
        `predict_block_probs_batch` / `step_probs_batch` over non-overlapping
        `context_len` blocks (and any final partial block).
        """
        n = len(data)
        vocab = self.config.vocab_size
        if n == 0:
            return 0, np.empty((0, vocab), dtype=np.int64)

        tokens = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
        ctx_len = self.config.context_len
        probs = np.empty((n, vocab), dtype=np.int64)

        n_full = n // ctx_len
        rem = n % ctx_len

        if n_full > 0:
            full_blocks = tokens[: n_full * ctx_len].reshape(n_full, ctx_len)
            for start in range(0, n_full, _EVAL_BATCH_BLOCKS):
                end = min(start + _EVAL_BATCH_BLOCKS, n_full)
                block_probs = self.predict_block_probs_batch(full_blocks[start:end])
                probs[start * ctx_len : end * ctx_len] = block_probs.reshape(-1, vocab)

        if rem > 0:
            tail_block = tokens[n_full * ctx_len :][None, :]
            tail_probs = self.predict_block_probs_batch(tail_block)
            probs[n_full * ctx_len :] = tail_probs[0]

        total_loss = fixed_point_nll_bits(probs, tokens)
        return total_loss, probs

    def _compute_layer_cache(
        self,
        h_norm: np.ndarray,
        layer: int,
        cached_q: np.ndarray | None = None,
        cached_k: np.ndarray | None = None,
        cached_v: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute attention heads and output for one layer, returning `(q, k, v, attn_concat, attn_delta)`."""
        cfg = self.config
        p = f"layer{layer}"
        b_size, seq_len, d_model = h_norm.shape
        n_heads = cfg.n_heads
        d_h = d_model // n_heads
        q_act = 1 << self._act_q_bits
        attn_scale = math.isqrt(d_h * q_act * q_act)
        exp_lut, exp_lut_max = get_exp_lut(self._act_q_bits)

        if cached_k is None:
            k_all = self._linear(
                h_norm, self.params[f"{p}_w_k"], bias=self._bias(f"{p}_b_k")
            )
            k_heads = k_all.reshape(b_size, seq_len, n_heads, d_h).transpose(0, 2, 1, 3)
        else:
            k_heads = cached_k

        if cached_v is None:
            if cfg.use_wv_wo:
                v_all = self._linear(
                    h_norm, self.params[f"{p}_w_v"], bias=self._bias(f"{p}_b_v")
                )
            else:
                v_all = h_norm
            v_heads = v_all.reshape(b_size, seq_len, n_heads, d_h).transpose(0, 2, 1, 3)
        else:
            v_heads = cached_v

        if cached_q is None:
            q_all = self._linear(
                h_norm, self.params[f"{p}_w_q"], bias=self._bias(f"{p}_b_q")
            )
            q_heads = q_all.reshape(b_size, seq_len, n_heads, d_h).transpose(0, 2, 1, 3)
        else:
            q_heads = cached_q

        scores = np.matmul(q_heads, k_heads.transpose(0, 1, 3, 2)) // attn_scale
        mask_4d, c_q12 = _get_causal_attn_tables(seq_len)
        neg_inf = np.int64(-(1 << 50))
        masked_scores = np.where(mask_4d, scores, neg_inf)
        max_s = np.max(masked_scores, axis=-1, keepdims=True)
        shifted = max_s - masked_scores
        np.clip(shifted, 0, exp_lut_max, out=shifted)
        weights = np.where(mask_4d, exp_lut[shifted], np.int64(0))
        w_sum = np.sum(weights, axis=-1, keepdims=True, dtype=np.int64)
        a_q12 = (weights * Q12) // w_sum
        a_delta = (_ATTN_BETA * a_q12 - _ATTN_GAMMA * c_q12) >> 8
        attn_concat = (
            (np.matmul(a_delta, v_heads) >> 12)
            .transpose(0, 2, 1, 3)
            .reshape(b_size, seq_len, d_model)
        )
        if cfg.use_wv_wo:
            attn_delta = self._linear(
                attn_concat, self.params[f"{p}_w_o"], bias=self._bias(f"{p}_b_o")
            )
        else:
            attn_delta = attn_concat
        return q_heads, k_heads, v_heads, attn_concat, attn_delta

    def _head_loss_from_h_final(
        self, h_final: np.ndarray, targets: np.ndarray
    ) -> int:
        """Compute exact integer sequence NLL from `h_final` via `lm_head` + softmax."""
        logits = self._linear(
            h_final, self.params["lm_head"], bias=self._bias("b_lm_head")
        )
        if self.unigram_bias is not None:
            logits = logits + self.unigram_bias
        probs = self._softmax(logits)
        return fixed_point_nll_bits(probs.reshape(-1, self.config.vocab_size), targets)

    def _first_affected_stage(
        self, changed_keys: set[str] | frozenset[str]
    ) -> tuple[bool, int]:
        """Return `(embed_changed, first_layer)` for a set of modified parameter keys."""
        embed_changed = ("wte" in changed_keys) or ("wpe" in changed_keys)
        if embed_changed:
            return True, 0
        n_layers = self.config.n_layers
        for layer in range(n_layers):
            prefix = f"layer{layer}_"
            for key in changed_keys:
                if key.startswith(prefix):
                    return False, layer
        return False, n_layers

    def build_eval_cache(self, data: bytes) -> EvalCache:
        """Build bit-exact cached per-layer activations for `data` under current params."""
        n = len(data)
        if n == 0:
            return EvalCache(chunks=[], base_loss=0)

        cfg = self.config
        tokens = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
        ctx_len = cfg.context_len
        n_full = n // ctx_len
        rem = n % ctx_len

        raw_chunks: list[tuple[np.ndarray, np.ndarray]] = []
        if n_full > 0:
            full_blocks = tokens[: n_full * ctx_len].reshape(n_full, ctx_len)
            for start in range(0, n_full, _EVAL_BATCH_BLOCKS):
                end = min(start + _EVAL_BATCH_BLOCKS, n_full)
                raw_chunks.append(
                    (full_blocks[start:end], tokens[start * ctx_len : end * ctx_len])
                )
        if rem > 0:
            raw_chunks.append((tokens[n_full * ctx_len :][None, :], tokens[n_full * ctx_len :]))

        chunks: list[_EvalChunkCache] = []
        total_loss = 0
        for blocks, targets in raw_chunks:
            x0 = self._embed_bos_prefixed_batch(blocks)
            x = x0
            h_norms: list[np.ndarray] = []
            q_list: list[np.ndarray] = []
            k_list: list[np.ndarray] = []
            v_list: list[np.ndarray] = []
            attn_concats: list[np.ndarray] = []
            attn_deltas: list[np.ndarray] = []
            mlp_hiddens: list[np.ndarray] = []
            mlp_outs: list[np.ndarray] = []
            x_outs: list[np.ndarray] = []

            for layer in range(cfg.n_layers):
                p = f"layer{layer}"
                h_norm = self._rmsnorm(x)
                q_h, k_h, v_h, attn_concat, attn_delta = self._compute_layer_cache(
                    h_norm, layer
                )
                mlp_hidden = self._linear(
                    h_norm, self.params[f"{p}_w_ff1"], bias=self._bias(f"{p}_b_ff1")
                )
                np.maximum(mlp_hidden, 0, out=mlp_hidden)
                if self._weight_q_bits > 7:
                    np.minimum(mlp_hidden, self._mlp_clip, out=mlp_hidden)
                mlp_out = self._linear(
                    mlp_hidden, self.params[f"{p}_w_ff2"], bias=self._bias(f"{p}_b_ff2")
                )
                x = x + attn_delta + ((_BETA_FF * mlp_out) >> 8)
                np.clip(x, -_ACT_CLIP, _ACT_CLIP, out=x)

                h_norms.append(h_norm)
                q_list.append(q_h)
                k_list.append(k_h)
                v_list.append(v_h)
                attn_concats.append(attn_concat)
                attn_deltas.append(attn_delta)
                mlp_hiddens.append(mlp_hidden)
                mlp_outs.append(mlp_out)
                x_outs.append(x)

            h_final = self._rmsnorm(x)
            total_loss += self._head_loss_from_h_final(h_final, targets)
            chunks.append(
                _EvalChunkCache(
                    blocks=blocks,
                    targets=targets,
                    x0=x0,
                    h_norm=h_norms,
                    q_heads=q_list,
                    k_heads=k_list,
                    v_heads=v_list,
                    attn_concat=attn_concats,
                    attn_delta=attn_deltas,
                    mlp_hidden=mlp_hiddens,
                    mlp_out=mlp_outs,
                    x_out=x_outs,
                    h_final=h_final,
                )
            )

        return EvalCache(chunks=chunks, base_loss=total_loss)

    def evaluate_loss_from_cache(
        self, cache: EvalCache, changed_keys: set[str] | frozenset[str]
    ) -> int:
        """Evaluate bit-exact sequence NLL reusing cached activations for untouched layers."""
        if not cache.chunks:
            return 0
        if not changed_keys:
            return cache.base_loss

        cfg = self.config
        n_layers = cfg.n_layers
        embed_changed, first_layer = self._first_affected_stage(changed_keys)

        total_loss = 0
        if not embed_changed and first_layer == n_layers:
            for chunk in cache.chunks:
                total_loss += self._head_loss_from_h_final(chunk.h_final, chunk.targets)
            return total_loss

        for chunk in cache.chunks:
            if embed_changed:
                x = self._embed_bos_prefixed_batch(chunk.blocks)
                dirty = True
            else:
                x = chunk.x0 if first_layer == 0 else chunk.x_out[first_layer - 1]
                dirty = False

            for layer in range(first_layer, n_layers):
                if dirty:
                    h_norm = self._rmsnorm(x)
                    attn_delta = self._shaped_causal_attention(
                        h_norm, layer, last_only=False
                    )
                    mlp_out = self._parallel_mlp(h_norm, layer)
                    x = x + attn_delta + ((_BETA_FF * mlp_out) >> 8)
                    np.clip(x, -_ACT_CLIP, _ACT_CLIP, out=x)
                else:
                    p = f"layer{layer}"
                    q_ch = f"{p}_w_q" in changed_keys or f"{p}_b_q" in changed_keys
                    k_ch = f"{p}_w_k" in changed_keys or f"{p}_b_k" in changed_keys
                    v_ch = f"{p}_w_v" in changed_keys or f"{p}_b_v" in changed_keys
                    o_ch = f"{p}_w_o" in changed_keys or f"{p}_b_o" in changed_keys
                    ff1_ch = f"{p}_w_ff1" in changed_keys or f"{p}_b_ff1" in changed_keys
                    ff2_ch = f"{p}_w_ff2" in changed_keys or f"{p}_b_ff2" in changed_keys
                    h_norm = chunk.h_norm[layer]

                    if q_ch or k_ch or v_ch:
                        attn_delta = self._shaped_causal_attention(
                            h_norm,
                            layer,
                            last_only=False,
                            cached_q=None if q_ch else chunk.q_heads[layer],
                            cached_k=None if k_ch else chunk.k_heads[layer],
                            cached_v=None if v_ch else chunk.v_heads[layer],
                        )
                    elif o_ch and cfg.use_wv_wo:
                        attn_delta = self._linear(
                            chunk.attn_concat[layer],
                            self.params[f"{p}_w_o"],
                            bias=self._bias(f"{p}_b_o"),
                        )
                    else:
                        attn_delta = chunk.attn_delta[layer]

                    if ff1_ch:
                        mlp_out = self._parallel_mlp(h_norm, layer)
                    elif ff2_ch:
                        mlp_out = self._linear(
                            chunk.mlp_hidden[layer],
                            self.params[f"{p}_w_ff2"],
                            bias=self._bias(f"{p}_b_ff2"),
                        )
                    else:
                        mlp_out = chunk.mlp_out[layer]

                    x = x + attn_delta + ((_BETA_FF * mlp_out) >> 8)
                    np.clip(x, -_ACT_CLIP, _ACT_CLIP, out=x)
                    dirty = True

            h_final = self._rmsnorm(x)
            total_loss += self._head_loss_from_h_final(h_final, chunk.targets)

        return total_loss

    def update_eval_cache(
        self,
        cache: EvalCache,
        changed_keys: set[str] | frozenset[str],
        new_loss: int | None = None,
    ) -> None:
        """Incrementally update `cache` in-place after committing `changed_keys`."""
        if not cache.chunks or not changed_keys:
            if new_loss is not None:
                cache.base_loss = new_loss
            return

        cfg = self.config
        n_layers = cfg.n_layers
        embed_changed, first_layer = self._first_affected_stage(changed_keys)

        if not embed_changed and first_layer == n_layers:
            if new_loss is not None:
                cache.base_loss = new_loss
            else:
                total_loss = 0
                for chunk in cache.chunks:
                    total_loss += self._head_loss_from_h_final(
                        chunk.h_final, chunk.targets
                    )
                cache.base_loss = total_loss
            return

        total_loss = 0
        for chunk in cache.chunks:
            if embed_changed:
                chunk.x0 = self._embed_bos_prefixed_batch(chunk.blocks)
                x = chunk.x0
                dirty = True
            else:
                x = chunk.x0 if first_layer == 0 else chunk.x_out[first_layer - 1]
                dirty = False

            for layer in range(first_layer, n_layers):
                p = f"layer{layer}"
                if dirty:
                    h_norm = self._rmsnorm(x)
                    q_h, k_h, v_h, attn_concat, attn_delta = self._compute_layer_cache(
                        h_norm, layer
                    )
                    mlp_hidden = self._linear(
                        h_norm, self.params[f"{p}_w_ff1"], bias=self._bias(f"{p}_b_ff1")
                    )
                    np.maximum(mlp_hidden, 0, out=mlp_hidden)
                    if self._weight_q_bits > 7:
                        np.minimum(mlp_hidden, self._mlp_clip, out=mlp_hidden)
                    mlp_out = self._linear(
                        mlp_hidden,
                        self.params[f"{p}_w_ff2"],
                        bias=self._bias(f"{p}_b_ff2"),
                    )
                    x = x + attn_delta + ((_BETA_FF * mlp_out) >> 8)
                    np.clip(x, -_ACT_CLIP, _ACT_CLIP, out=x)

                    chunk.h_norm[layer] = h_norm
                    chunk.q_heads[layer] = q_h
                    chunk.k_heads[layer] = k_h
                    chunk.v_heads[layer] = v_h
                    chunk.attn_concat[layer] = attn_concat
                    chunk.attn_delta[layer] = attn_delta
                    chunk.mlp_hidden[layer] = mlp_hidden
                    chunk.mlp_out[layer] = mlp_out
                    chunk.x_out[layer] = x
                else:
                    q_ch = f"{p}_w_q" in changed_keys or f"{p}_b_q" in changed_keys
                    k_ch = f"{p}_w_k" in changed_keys or f"{p}_b_k" in changed_keys
                    v_ch = f"{p}_w_v" in changed_keys or f"{p}_b_v" in changed_keys
                    o_ch = f"{p}_w_o" in changed_keys or f"{p}_b_o" in changed_keys
                    ff1_ch = f"{p}_w_ff1" in changed_keys or f"{p}_b_ff1" in changed_keys
                    ff2_ch = f"{p}_w_ff2" in changed_keys or f"{p}_b_ff2" in changed_keys
                    h_norm = chunk.h_norm[layer]

                    if q_ch or k_ch or v_ch:
                        q_h, k_h, v_h, attn_concat, attn_delta = (
                            self._compute_layer_cache(
                                h_norm,
                                layer,
                                cached_q=None if q_ch else chunk.q_heads[layer],
                                cached_k=None if k_ch else chunk.k_heads[layer],
                                cached_v=None if v_ch else chunk.v_heads[layer],
                            )
                        )
                        chunk.q_heads[layer] = q_h
                        chunk.k_heads[layer] = k_h
                        chunk.v_heads[layer] = v_h
                        chunk.attn_concat[layer] = attn_concat
                        chunk.attn_delta[layer] = attn_delta
                    elif o_ch and cfg.use_wv_wo:
                        attn_delta = self._linear(
                            chunk.attn_concat[layer],
                            self.params[f"{p}_w_o"],
                            bias=self._bias(f"{p}_b_o"),
                        )
                        chunk.attn_delta[layer] = attn_delta
                    else:
                        attn_delta = chunk.attn_delta[layer]

                    if ff1_ch:
                        mlp_hidden = self._linear(
                            h_norm,
                            self.params[f"{p}_w_ff1"],
                            bias=self._bias(f"{p}_b_ff1"),
                        )
                        np.maximum(mlp_hidden, 0, out=mlp_hidden)
                        if self._weight_q_bits > 7:
                            np.minimum(mlp_hidden, self._mlp_clip, out=mlp_hidden)
                        mlp_out = self._linear(
                            mlp_hidden,
                            self.params[f"{p}_w_ff2"],
                            bias=self._bias(f"{p}_b_ff2"),
                        )
                        chunk.mlp_hidden[layer] = mlp_hidden
                        chunk.mlp_out[layer] = mlp_out
                    elif ff2_ch:
                        mlp_out = self._linear(
                            chunk.mlp_hidden[layer],
                            self.params[f"{p}_w_ff2"],
                            bias=self._bias(f"{p}_b_ff2"),
                        )
                        chunk.mlp_out[layer] = mlp_out
                    else:
                        mlp_out = chunk.mlp_out[layer]

                    x = x + attn_delta + ((_BETA_FF * mlp_out) >> 8)
                    np.clip(x, -_ACT_CLIP, _ACT_CLIP, out=x)
                    chunk.x_out[layer] = x
                    dirty = True

            chunk.h_final = self._rmsnorm(x)
            if new_loss is None:
                total_loss += self._head_loss_from_h_final(chunk.h_final, chunk.targets)

        cache.base_loss = new_loss if new_loss is not None else total_loss
