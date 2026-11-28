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

from .primitives import (
    EXP_LUT,
    EXP_LUT_MAX,
    Q8,
    Q12,
    TOTAL_FREQ,
    decode_unigram_prior_bias,
    deterministic_softmax,
    fixed_point_nll_bits,
    int_linear,
    int_rmsnorm,
    probs_to_cdf,
)

# Safe activation clamp to prevent int64 overflow under extreme int8 weights.
_ACT_CLIP: int = 1 << 20
# Fixed Q8 shaping constants for true-outer-residual SAS-P attention & MLP.
_ATTN_BETA: int = 256
_ATTN_GAMMA: int = 256
_BETA_FF: int = 32  # 32/256 = 0.125 in Q8
# Super-batch size (in blocks) for memory-bounded evaluate_sequence_loss.
_EVAL_BATCH_BLOCKS: int = 1024


@dataclass(frozen=True)
class SASPConfig:
    vocab_size: int = 256
    d_model: int = 32
    n_heads: int = 2
    d_ff: int = 64
    n_layers: int = 2
    context_len: int = 32
    init_seed: int = 42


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

        rng = np.random.Generator(np.random.PCG64(cfg.init_seed))
        self.params: dict[str, np.ndarray] = self._init_params(rng, cfg)
        self.out_scale: np.int64 = np.int64(256)
        self.unigram_prior: np.ndarray | None = None
        self.unigram_bias: np.ndarray | None = None

    @staticmethod
    def _init_params(
        rng: np.random.Generator, cfg: SASPConfig
    ) -> dict[str, np.ndarray]:
        def rand_w(shape: tuple[int, ...], bound: int) -> np.ndarray:
            arr = rng.integers(-bound, bound + 1, size=shape, dtype=np.int16)
            return np.clip(arr, -127, 127).astype(np.int8)

        params: dict[str, np.ndarray] = {
            "wte": rand_w((cfg.vocab_size, cfg.d_model), 32),
            "wpe": rand_w((cfg.context_len, cfg.d_model), 16),
        }
        for layer in range(cfg.n_layers):
            p = f"layer{layer}"
            params[f"{p}_w_q"] = rand_w((cfg.d_model, cfg.d_model), 8)
            params[f"{p}_w_k"] = rand_w((cfg.d_model, cfg.d_model), 8)
            params[f"{p}_w_ff1"] = rand_w((cfg.d_model, cfg.d_ff), 8)
            params[f"{p}_w_ff2"] = rand_w((cfg.d_ff, cfg.d_model), 8)

        params["lm_head"] = rand_w((cfg.d_model, cfg.vocab_size), 4)
        return params

    def body_matrix_names(self) -> list[str]:
        """Return ordered names of body matrices (wpe + per-layer Wq, Wk, W1, W2)."""
        names: list[str] = ["wpe"]
        for layer in range(self.config.n_layers):
            p = f"layer{layer}"
            names.extend(
                [f"{p}_w_q", f"{p}_w_k", f"{p}_w_ff1", f"{p}_w_ff2"]
            )
        return names

    def body_matrices(self) -> list[np.ndarray]:
        """Return body parameter tensors in `body_matrix_names()` order."""
        return [self.params[k] for k in self.body_matrix_names()]

    def head_matrix_names(self) -> list[str]:
        """Return ordered names of head matrices (`wte`, `lm_head`)."""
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
        self.unigram_bias = decode_unigram_prior_bias(self.unigram_prior)

    def clone(self) -> SASPModel:
        """Return a deep copy of this model with identical int8 weights and prior."""
        cloned = SASPModel.__new__(SASPModel)
        cloned.config = self.config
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
        attn_scale = math.isqrt(d_h * Q8 * Q8)

        k_all = int_linear(h_norm, self.params[f"{p}_w_k"])
        k_heads = k_all.reshape(b_size, seq_len, n_heads, d_h).transpose(0, 2, 1, 3)
        v_heads = h_norm.reshape(b_size, seq_len, n_heads, d_h).transpose(0, 2, 1, 3)

        if last_only:
            q_last = int_linear(h_norm[:, -1:, :], self.params[f"{p}_w_q"])
            q_heads = q_last.reshape(b_size, 1, n_heads, d_h).transpose(0, 2, 1, 3)
            # scores: (B, H, 1, T)
            scores = np.matmul(q_heads, k_heads.transpose(0, 1, 3, 2)) // attn_scale
            max_s = np.max(scores, axis=-1, keepdims=True)
            shifted = max_s - scores
            np.clip(shifted, 0, EXP_LUT_MAX, out=shifted)
            weights = EXP_LUT[shifted]
            w_sum = np.sum(weights, axis=-1, keepdims=True, dtype=np.int64)
            a_q12 = (weights * Q12) // w_sum  # (B, H, 1, T)
            c_q12 = Q12 // seq_len
            a_delta = (_ATTN_BETA * a_q12 - _ATTN_GAMMA * c_q12) >> 8
            attn_delta = np.matmul(a_delta, v_heads) >> 12  # (B, H, 1, d_h)
            return attn_delta.transpose(0, 2, 1, 3).reshape(b_size, 1, d_model)

        q_all = int_linear(h_norm, self.params[f"{p}_w_q"])
        q_heads = q_all.reshape(b_size, seq_len, n_heads, d_h).transpose(0, 2, 1, 3)
        # scores: (B, H, T, T)
        scores = np.matmul(q_heads, k_heads.transpose(0, 1, 3, 2)) // attn_scale

        # Causal mask: future positions (j > i) are strictly excluded.
        causal_mask = np.tril(np.ones((seq_len, seq_len), dtype=bool))
        neg_inf = np.int64(-(1 << 50))
        masked_scores = np.where(causal_mask[None, None, :, :], scores, neg_inf)
        max_s = np.max(masked_scores, axis=-1, keepdims=True)
        shifted = max_s - masked_scores
        np.clip(shifted, 0, EXP_LUT_MAX, out=shifted)
        weights = np.where(causal_mask[None, None, :, :], EXP_LUT[shifted], np.int64(0))
        w_sum = np.sum(weights, axis=-1, keepdims=True, dtype=np.int64)
        a_q12 = (weights * Q12) // w_sum  # (B, H, T, T)

        row_lens = np.arange(1, seq_len + 1, dtype=np.int64)[:, None]
        c_q12 = np.where(causal_mask, Q12 // row_lens, np.int64(0))[None, None, :, :]
        a_delta = (_ATTN_BETA * a_q12 - _ATTN_GAMMA * c_q12) >> 8
        attn_delta = np.matmul(a_delta, v_heads) >> 12  # (B, H, T, d_h)
        return attn_delta.transpose(0, 2, 1, 3).reshape(b_size, seq_len, d_model)

    def _parallel_mlp(self, h_norm: np.ndarray, layer: int) -> np.ndarray:
        """Bias-free parallel ReLU MLP sub-block."""
        p = f"layer{layer}"
        hidden = int_linear(h_norm, self.params[f"{p}_w_ff1"])
        np.maximum(hidden, 0, out=hidden)
        return int_linear(hidden, self.params[f"{p}_w_ff2"])

    def _forward_hidden(self, x: np.ndarray, last_only: bool = False) -> np.ndarray:
        """Run all SAS-P layers and untied lm_head on initial residual state (B, T, d_model)."""
        cfg = self.config
        for layer in range(cfg.n_layers):
            is_last_layer = layer == cfg.n_layers - 1
            h_norm = int_rmsnorm(x)
            if last_only and is_last_layer:
                attn_delta = self._shaped_causal_attention(h_norm, layer, last_only=True)
                mlp_out = self._parallel_mlp(h_norm[:, -1:, :], layer)
                x = x[:, -1:, :] + attn_delta + ((_BETA_FF * mlp_out) >> 8)
            else:
                attn_delta = self._shaped_causal_attention(h_norm, layer, last_only=False)
                mlp_out = self._parallel_mlp(h_norm, layer)
                x = x + attn_delta + ((_BETA_FF * mlp_out) >> 8)
            np.clip(x, -_ACT_CLIP, _ACT_CLIP, out=x)

        h_final = int_rmsnorm(x)
        logits = int_linear(h_final, self.params["lm_head"])
        if self.unigram_bias is not None:
            logits = logits + self.unigram_bias
        return logits

    def _embed_tokens_batch(self, tokens_batch: np.ndarray) -> np.ndarray:
        """Embed (B, T) token indices into initial Q8 int64 residual state."""
        seq_len = tokens_batch.shape[1]
        tok = self.params["wte"][tokens_batch].astype(np.int64)
        pos = self.params["wpe"][:seq_len].astype(np.int64)[None, :, :]
        return (tok + pos) << 1

    def _embed_bos_prefixed_batch(self, blocks: np.ndarray) -> np.ndarray:
        """Build (B, L, d_model) embeddings for block prediction: [BOS=wpe[0], b_0, ..., b_{L-2}]."""
        b_size, seq_len = blocks.shape
        d_model = self.config.d_model
        x0 = np.empty((b_size, seq_len, d_model), dtype=np.int64)
        bos0 = self.params["wpe"][0].astype(np.int64) << 1
        x0[:, 0, :] = bos0
        if seq_len > 1:
            tok = self.params["wte"][blocks[:, : seq_len - 1]].astype(np.int64)
            pos = self.params["wpe"][1:seq_len].astype(np.int64)[None, :, :]
            x0[:, 1:, :] = (tok + pos) << 1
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
        return deterministic_softmax(logits)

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
        return deterministic_softmax(logits)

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
        attn_scale = math.isqrt(d_h * Q8 * Q8)
        c_q12 = Q12 // (pos + 1)

        pos_vec = self.params["wpe"][pos].astype(np.int64)
        if pos == 0:
            bos0 = pos_vec << 1
            x = np.broadcast_to(bos0[None, :], (b_size, d_model)).copy()
        else:
            if prev_tokens is None:
                raise ValueError("prev_tokens must be provided when pos > 0")
            pt = np.asarray(prev_tokens, dtype=np.int64)
            if pt.shape != (b_size,):
                raise ValueError(
                    f"prev_tokens shape {pt.shape} does not match batch_size {b_size}"
                )
            x = (self.params["wte"][pt].astype(np.int64) + pos_vec[None, :]) << 1

        for layer in range(cfg.n_layers):
            p = f"layer{layer}"
            h_norm = int_rmsnorm(x)  # (B, d_model)

            q_t = int_linear(h_norm, self.params[f"{p}_w_q"]).reshape(
                b_size, n_heads, 1, d_h
            )
            k_t = int_linear(h_norm, self.params[f"{p}_w_k"]).reshape(
                b_size, n_heads, 1, d_h
            )
            v_t = h_norm.reshape(b_size, n_heads, 1, d_h)

            cache_l = kv_cache[layer]
            cache_l["k"][:, :, pos : pos + 1, :] = k_t
            cache_l["v"][:, :, pos : pos + 1, :] = v_t

            k_seq = cache_l["k"][:, :, : pos + 1, :]  # (B, H, pos+1, d_h)
            v_seq = cache_l["v"][:, :, : pos + 1, :]  # (B, H, pos+1, d_h)

            scores = np.matmul(q_t, k_seq.transpose(0, 1, 3, 2)) // attn_scale
            max_s = np.max(scores, axis=-1, keepdims=True)
            shifted = max_s - scores
            np.clip(shifted, 0, EXP_LUT_MAX, out=shifted)
            weights = EXP_LUT[shifted]
            w_sum = np.sum(weights, axis=-1, keepdims=True, dtype=np.int64)
            a_q12 = (weights * Q12) // w_sum  # (B, H, 1, pos+1)
            a_delta = (_ATTN_BETA * a_q12 - _ATTN_GAMMA * c_q12) >> 8
            attn_delta = (np.matmul(a_delta, v_seq) >> 12).reshape(b_size, d_model)

            mlp_out = self._parallel_mlp(h_norm, layer)
            x = x + attn_delta + ((_BETA_FF * mlp_out) >> 8)
            np.clip(x, -_ACT_CLIP, _ACT_CLIP, out=x)

        h_final = int_rmsnorm(x)
        logits = int_linear(h_final, self.params["lm_head"])
        if self.unigram_bias is not None:
            logits = logits + self.unigram_bias
        return deterministic_softmax(logits)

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
        x0[0, 0, :] = self.params["wpe"][0].astype(np.int64) << 1
        if ctx.size > 0:
            tok = self.params["wte"][ctx].astype(np.int64)
            pos = self.params["wpe"][1:seq_len].astype(np.int64)
            x0[0, 1:, :] = (tok + pos) << 1

        logits = self._forward_hidden(x0, last_only=True)[0, 0]
        probs = deterministic_softmax(logits)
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
