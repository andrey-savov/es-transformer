"""Unit tests for sas_compressor.model (integer-only v5 SAS-P Transformer)."""

from __future__ import annotations

import ast
import inspect
import time
import unittest

import numpy as np

from sas_compressor import model as model_mod
from sas_compressor.model import SASPConfig, SASPModel
from sas_compressor.primitives import (
    LOG_SCALE,
    TOTAL_FREQ,
    compute_unigram_prior,
    probs_to_cdf,
)


class TestSASPModel(unittest.TestCase):
    def test_config_init_and_parameter_groups(self) -> None:
        cfg = SASPConfig()
        self.assertEqual(cfg.vocab_size, 256)
        self.assertEqual(cfg.d_model, 32)
        self.assertEqual(cfg.n_heads, 2)
        self.assertEqual(cfg.d_ff, 64)
        self.assertEqual(cfg.n_layers, 2)
        self.assertEqual(cfg.context_len, 32)
        self.assertEqual(cfg.init_seed, 42)

        m1 = SASPModel(cfg)
        m2 = SASPModel(cfg)
        self.assertEqual(list(m1.params.keys()), list(m2.params.keys()))
        # Exact 11 trainable matrices: 9 body + 2 head
        body_names = m1.body_matrix_names()
        head_names = m1.head_matrix_names()
        self.assertEqual(len(body_names), 9)
        self.assertEqual(head_names, ["wte", "lm_head"])
        self.assertEqual(len(m1.params), 11)
        self.assertEqual(set(body_names) | set(head_names), set(m1.params.keys()))
        self.assertEqual(set(body_names) & set(head_names), set())
        self.assertEqual(len(m1.body_matrices()), 9)
        self.assertEqual(len(m1.head_matrices()), 2)

        for k in m1.params:
            w = m1.params[k]
            self.assertEqual(w.dtype, np.int8, f"Param {k} is not int8")
            self.assertTrue(
                np.all((w >= -127) & (w <= 127)), f"Param {k} out of [-127, 127]"
            )
            np.testing.assert_array_equal(w, m2.params[k])

        # Verify untied lm_head & small init bounds
        self.assertEqual(m1.params["lm_head"].shape, (cfg.d_model, cfg.vocab_size))
        self.assertTrue(np.all(np.abs(m1.params["lm_head"]) <= 4))
        for layer in range(cfg.n_layers):
            for suffix in ("w_q", "w_k", "w_ff1", "w_ff2"):
                self.assertTrue(np.all(np.abs(m1.params[f"layer{layer}_{suffix}"]) <= 8))

        m3 = SASPModel(SASPConfig(init_seed=99))
        self.assertFalse(np.array_equal(m1.params["wte"], m3.params["wte"]))

    def test_clone_independence(self) -> None:
        m1 = SASPModel()
        m2 = m1.clone()
        self.assertEqual(list(m1.params.keys()), list(m2.params.keys()))
        for k in m1.params:
            np.testing.assert_array_equal(m1.params[k], m2.params[k])
        m2.params["lm_head"][0, 0] = np.int8(55)
        self.assertNotEqual(int(m1.params["lm_head"][0, 0]), 55)

    def test_zero_qk_gives_exact_zero_attention_delta(self) -> None:
        """When Q @ K.T == 0, A_delta = (256*A_q12 - 256*C_q12) >> 8 must be exact 0."""
        m = SASPModel()
        m.params["layer0_w_q"].fill(0)
        m.params["layer0_w_k"].fill(0)
        rng = np.random.Generator(np.random.PCG64(11))
        h_norm = rng.integers(-500, 500, size=(2, 16, 32), dtype=np.int64)
        attn_full = m._shaped_causal_attention(h_norm, 0, last_only=False)
        attn_last = m._shaped_causal_attention(h_norm, 0, last_only=True)
        self.assertTrue(np.all(attn_full == 0))
        self.assertTrue(np.all(attn_last == 0))

    def test_causal_prefix_invariance_len64_and_default(self) -> None:
        """forward_logits(tokens[:k]) == forward_logits(tokens)[:k] for all k in 1..64."""
        for ctx_len in (32, 64):
            m = SASPModel(SASPConfig(context_len=ctx_len))
            rng = np.random.Generator(np.random.PCG64(ctx_len + 100))
            tokens = rng.integers(0, 256, size=ctx_len, dtype=np.int64)
            full_logits = m.forward_logits(tokens)
            self.assertEqual(full_logits.dtype, np.int64)
            self.assertEqual(full_logits.shape, (ctx_len, 256))
            for k in range(1, ctx_len + 1):
                prefix_logits = m.forward_logits(tokens[:k])
                np.testing.assert_array_equal(
                    prefix_logits,
                    full_logits[:k],
                    err_msg=f"Prefix invariance failed at ctx_len={ctx_len}, k={k}",
                )

    def test_predict_next_cdf_contexts(self) -> None:
        m = SASPModel()
        # Empty context
        cdf_empty = m.predict_next_cdf(np.array([], dtype=np.int64))
        self.assertEqual(cdf_empty.dtype, np.int64)
        self.assertEqual(cdf_empty.shape, (257,))
        self.assertEqual(int(cdf_empty[0]), 0)
        self.assertEqual(int(cdf_empty[-1]), TOTAL_FREQ)
        self.assertTrue(np.all(np.diff(cdf_empty) >= 1))

        # Empty context must depend on model weights (lm_head / wpe[0])
        m2 = m.clone()
        m2.params["lm_head"][:, 65] = np.int8(100)
        cdf_empty_mod = m2.predict_next_cdf(np.array([], dtype=np.int64))
        self.assertFalse(np.array_equal(cdf_empty, cdf_empty_mod))

        # Long context (>= context_len) slices consistently
        rng = np.random.Generator(np.random.PCG64(7))
        long_ctx = rng.integers(0, 256, size=80, dtype=np.int64)
        cdf_long = m.predict_next_cdf(long_ctx)
        cdf_sliced = m.predict_next_cdf(long_ctx[-m.config.context_len :])
        np.testing.assert_array_equal(cdf_long, cdf_sliced)

    def test_kv_cache_step_matches_block_batch_bit_exact(self) -> None:
        """Critical invariant: step_probs_batch + KV-cache == predict_block_probs_batch."""
        m = SASPModel()
        rng = np.random.Generator(np.random.PCG64(2025))
        for batch_size, seq_len in ((1, 1), (4, 7), (16, 32)):
            blocks = rng.integers(0, 256, size=(batch_size, seq_len), dtype=np.int64)
            batch_probs = m.predict_block_probs_batch(blocks)
            self.assertEqual(batch_probs.dtype, np.int64)
            self.assertEqual(batch_probs.shape, (batch_size, seq_len, 256))
            self.assertTrue(np.all(batch_probs >= 1))
            self.assertTrue(np.all(np.sum(batch_probs, axis=-1) == TOTAL_FREQ))

            kv = m.init_kv_cache(batch_size)
            for pos in range(seq_len):
                prev = None if pos == 0 else blocks[:, pos - 1]
                step_probs = m.step_probs_batch(prev, pos, kv)
                self.assertEqual(step_probs.dtype, np.int64)
                self.assertEqual(step_probs.shape, (batch_size, 256))
                np.testing.assert_array_equal(
                    step_probs,
                    batch_probs[:, pos, :],
                    err_msg=f"KV mismatch for B={batch_size}, L={seq_len}, pos={pos}",
                )

    def test_evaluate_sequence_loss_matches_block_and_single_cdf_bit_exact(
        self,
    ) -> None:
        """evaluate_sequence_loss matches non-overlapping block predict_next_cdf & KV-cache."""
        m = SASPModel()
        ctx_len = m.config.context_len
        rng = np.random.Generator(np.random.PCG64(2024))
        samples = [
            b"",
            b"A",
            b"hello world!",
            bytes(rng.integers(0, 256, size=32, dtype=np.uint8)),
            bytes(rng.integers(0, 256, size=33, dtype=np.uint8)),
            bytes(rng.integers(0, 256, size=95, dtype=np.uint8)),
        ]
        for data in samples:
            loss, probs = m.evaluate_sequence_loss(data)
            self.assertIsInstance(loss, int)
            self.assertEqual(probs.dtype, np.int64)
            self.assertEqual(probs.shape, (len(data), 256))
            tokens = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
            for i in range(len(data)):
                block_start = (i // ctx_len) * ctx_len
                expected_cdf = m.predict_next_cdf(tokens[block_start:i])
                actual_cdf = probs_to_cdf(probs[i])
                np.testing.assert_array_equal(
                    actual_cdf,
                    expected_cdf,
                    err_msg=f"Mismatch at byte {i} for len={len(data)}",
                )

    def test_extreme_weights_no_overflow_and_bit_exact(self) -> None:
        m = SASPModel()
        rng = np.random.Generator(np.random.PCG64(999))
        for k, v in m.params.items():
            signs = rng.choice(np.array([-127, 127], dtype=np.int8), size=v.shape)
            m.params[k] = signs

        data = b"extreme weight test " * 3  # 60 bytes > context_len
        loss, probs = m.evaluate_sequence_loss(data)
        self.assertIsInstance(loss, int)
        self.assertGreater(loss, 0)
        self.assertTrue(np.all(probs >= 1))
        self.assertTrue(np.all(np.sum(probs, axis=-1) == TOTAL_FREQ))

        # Verify KV-cache matches predict_block_probs_batch under extreme ±127 weights
        tokens = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
        block0 = tokens[: m.config.context_len][None, :]
        kv = m.init_kv_cache(1)
        for pos in range(m.config.context_len):
            prev = None if pos == 0 else block0[:, pos - 1]
            step_p = m.step_probs_batch(prev, pos, kv)[0]
            np.testing.assert_array_equal(step_p, probs[pos])

    def test_evaluate_sequence_loss_speed(self) -> None:
        m = SASPModel()
        data = (b"the quick brown fox jumps over the lazy dog. " * 200)[:8192]
        t0 = time.perf_counter()
        loss, probs = m.evaluate_sequence_loss(data)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(probs.shape, (8192, 256))
        bpb_x100 = (loss * 100) // (len(data) * LOG_SCALE)
        self.assertGreater(bpb_x100, 600)
        self.assertLess(bpb_x100, 1200)
        self.assertLess(elapsed_ms, 500.0, f"Too slow: {elapsed_ms:.1f} ms")

    def test_unigram_prior_step0_entropy_clone_and_bit_exact(self) -> None:
        """With unigram prior, Step-0 NLL matches Shannon H (~0.05 bpb) and KV-cache is bit-exact."""
        sample = b"the quick brown fox jumps over the lazy dog. " * 64
        prior_u8 = compute_unigram_prior(sample)

        m = SASPModel()
        m.set_unigram_prior(prior_u8)
        self.assertIsNotNone(m.unigram_prior)
        self.assertIsNotNone(m.unigram_bias)

        # Clone preserves prior independently
        c = m.clone()
        np.testing.assert_array_equal(c.unigram_prior, m.unigram_prior)
        np.testing.assert_array_equal(c.unigram_bias, m.unigram_bias)
        c.set_unigram_prior(None)
        self.assertIsNone(c.unigram_prior)
        self.assertIsNotNone(m.unigram_prior)

        # Step-0 NLL should be within 0.05 bpb of empirical Shannon byte entropy
        loss, _ = m.evaluate_sequence_loss(sample)
        nll_bpb = loss / (len(sample) * LOG_SCALE)
        counts = np.bincount(np.frombuffer(sample, dtype=np.uint8), minlength=256)
        nz = counts[counts > 0] / len(sample)
        shannon_h = float(-np.sum(nz * np.log2(nz)))
        self.assertLess(abs(nll_bpb - shannon_h), 0.05)

        # Bit-exactness between predict_block_probs_batch, step_probs_batch, and predict_next_cdf
        tokens = np.frombuffer(sample[:64], dtype=np.uint8).astype(np.int64)
        blocks = tokens.reshape(2, 32)
        block_probs = m.predict_block_probs_batch(blocks)
        kv = m.init_kv_cache(2)
        for pos in range(32):
            prev = None if pos == 0 else blocks[:, pos - 1]
            step_p = m.step_probs_batch(prev, pos, kv)
            np.testing.assert_array_equal(step_p, block_probs[:, pos, :])
            np.testing.assert_array_equal(
                probs_to_cdf(step_p[0]), m.predict_next_cdf(blocks[0, :pos])
            )

    def test_zero_float_ops_in_model(self) -> None:
        """AST audit: no float literals or true division `/` anywhere in model.py."""
        src = inspect.getsource(model_mod)
        tree = ast.parse(src)
        for sub in ast.walk(tree):
            if isinstance(sub, ast.BinOp):
                self.assertNotIsInstance(
                    sub.op, ast.Div, "Float division `/` found in model.py"
                )
            if isinstance(sub, ast.Constant):
                self.assertNotIsInstance(
                    sub.value, float, "Float literal found in model.py"
                )


if __name__ == "__main__":
    unittest.main()
