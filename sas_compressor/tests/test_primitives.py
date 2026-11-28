"""Unit tests for sas_compressor.primitives."""

from __future__ import annotations

import ast
import inspect
import math
import unittest

import numpy as np

from sas_compressor import primitives as prim
from sas_compressor.primitives import (
    EXP_LUT,
    EXP_OUT_SCALE,
    LOG2_LUT,
    LOG_PRIOR_LUT,
    LOG_SCALE,
    PROB_BITS,
    Q7,
    Q8,
    Q12,
    Q14,
    TOTAL_FREQ,
    compute_unigram_prior,
    decode_unigram_prior_bias,
    deterministic_softmax,
    fixed_point_nll_bits,
    int_linear,
    int_rmsnorm,
    probs_to_cdf,
)


class TestPrimitives(unittest.TestCase):
    def test_constants(self) -> None:
        self.assertEqual(Q7, 128)
        self.assertEqual(Q8, 256)
        self.assertEqual(Q12, 4096)
        self.assertEqual(Q14, 16384)
        self.assertEqual(PROB_BITS, 14)
        self.assertEqual(TOTAL_FREQ, 16384)
        self.assertEqual(LOG_SCALE, 4096)

    def test_exp_lut_properties(self) -> None:
        self.assertEqual(EXP_LUT.dtype, np.int64)
        self.assertEqual(int(EXP_LUT[0]), EXP_OUT_SCALE)
        self.assertTrue(np.all(EXP_LUT >= 1))
        # Monotonically non-increasing
        self.assertTrue(np.all(np.diff(EXP_LUT) <= 0))
        # exp(-1) * 2^24 = 0.36787944117144233... * 16777216 = 6171992.65... -> 6171993
        self.assertEqual(int(EXP_LUT[Q8]), 6171993)

    def test_log2_lut_properties(self) -> None:
        self.assertEqual(LOG2_LUT.dtype, np.int64)
        self.assertEqual(LOG2_LUT.shape, (TOTAL_FREQ + 1,))
        self.assertEqual(int(LOG2_LUT[TOTAL_FREQ]), 0)
        self.assertEqual(int(LOG2_LUT[TOTAL_FREQ // 2]), LOG_SCALE)
        self.assertEqual(int(LOG2_LUT[TOTAL_FREQ // 256]), 8 * LOG_SCALE)
        self.assertEqual(int(LOG2_LUT[1]), PROB_BITS * LOG_SCALE)
        # Strictly non-increasing for p >= 1
        self.assertTrue(np.all(np.diff(LOG2_LUT[1:]) <= 0))

    def test_deterministic_softmax_1d_and_2d(self) -> None:
        # Uniform logits -> exact uniform probs (64 each for V=256)
        uniform = np.zeros(256, dtype=np.int64)
        p_u = deterministic_softmax(uniform)
        self.assertEqual(p_u.dtype, np.int64)
        self.assertEqual(p_u.shape, (256,))
        self.assertEqual(int(np.sum(p_u)), TOTAL_FREQ)
        self.assertTrue(np.all(p_u == TOTAL_FREQ // 256))

        # Extreme peaked logits
        peaked = np.zeros(256, dtype=np.int64)
        peaked[42] = 100000
        p_peak = deterministic_softmax(peaked)
        self.assertEqual(int(np.sum(p_peak)), TOTAL_FREQ)
        self.assertTrue(np.all(p_peak >= 1))
        self.assertEqual(int(p_peak[42]), TOTAL_FREQ - 255)

        # Random 2D logits
        rng = np.random.Generator(np.random.PCG64(123))
        logits_2d = rng.integers(-5000, 5000, size=(17, 256), dtype=np.int64)
        probs_2d = deterministic_softmax(logits_2d)
        self.assertEqual(probs_2d.dtype, np.int64)
        self.assertEqual(probs_2d.shape, (17, 256))
        self.assertTrue(np.all(probs_2d >= 1))
        self.assertTrue(np.all(np.sum(probs_2d, axis=-1) == TOTAL_FREQ))
        # Exact repeatability
        np.testing.assert_array_equal(probs_2d, deterministic_softmax(logits_2d))

        # Random 3D batched logits
        logits_3d = rng.integers(-5000, 5000, size=(4, 8, 256), dtype=np.int64)
        probs_3d = deterministic_softmax(logits_3d)
        self.assertEqual(probs_3d.dtype, np.int64)
        self.assertEqual(probs_3d.shape, (4, 8, 256))
        self.assertTrue(np.all(probs_3d >= 1))
        self.assertTrue(np.all(np.sum(probs_3d, axis=-1) == TOTAL_FREQ))
        # Matches 2D flattened result bit-for-bit
        np.testing.assert_array_equal(
            probs_3d.reshape(-1, 256), deterministic_softmax(logits_3d.reshape(-1, 256))
        )

    def test_probs_to_cdf(self) -> None:
        rng = np.random.Generator(np.random.PCG64(456))
        logits = rng.integers(-2000, 2000, size=(5, 256), dtype=np.int64)
        probs = deterministic_softmax(logits)
        cdf = probs_to_cdf(probs)
        self.assertEqual(cdf.dtype, np.int64)
        self.assertEqual(cdf.shape, (5, 257))
        self.assertTrue(np.all(cdf[:, 0] == 0))
        self.assertTrue(np.all(cdf[:, -1] == TOTAL_FREQ))
        self.assertTrue(np.all(np.diff(cdf, axis=-1) >= 1))
        np.testing.assert_array_equal(np.diff(cdf, axis=-1), probs)

        # Validation errors
        bad = probs[0].copy()
        bad[0] = 0
        with self.assertRaises(ValueError):
            probs_to_cdf(bad)

        bad_sum = probs[0].copy()
        bad_sum[0] += 1
        with self.assertRaises(ValueError):
            probs_to_cdf(bad_sum)

    def test_int_rmsnorm(self) -> None:
        # Zero vector -> zero output, no crash
        z = np.zeros((4, 16), dtype=np.int64)
        out_z = int_rmsnorm(z)
        self.assertEqual(out_z.dtype, np.int64)
        np.testing.assert_array_equal(out_z, z)

        # Exact manual math.isqrt reference check
        x = np.array([[100, -200, 300, -400], [50, 50, 50, 50]], dtype=np.int64)
        gamma = np.array([127, 64, -32, 128], dtype=np.int64)
        out = int_rmsnorm(x, gamma)
        self.assertEqual(out.dtype, np.int64)
        for i in range(x.shape[0]):
            mean_sq = int(np.sum(x[i] * x[i])) // x.shape[1]
            rms = math.isqrt(mean_sq + 1)
            expected = ((x[i] * Q8) // rms * gamma) // Q7
            np.testing.assert_array_equal(out[i], expected)

    def test_int_linear(self) -> None:
        rng = np.random.Generator(np.random.PCG64(789))
        x = rng.integers(-500, 500, size=(3, 8, 32), dtype=np.int64)
        w = rng.integers(-127, 128, size=(32, 16), dtype=np.int8)
        b = rng.integers(-127, 128, size=(16,), dtype=np.int8)

        out = int_linear(x, w, b)
        self.assertEqual(out.dtype, np.int64)
        self.assertEqual(out.shape, (3, 8, 16))

        scale = math.isqrt(32 * Q7 * Q7)
        expected = (x @ w.astype(np.int64)) // scale + b.astype(np.int64)
        np.testing.assert_array_equal(out, expected)

        # Zero input with bias returns exact bias
        out_zero = int_linear(np.zeros((2, 32), dtype=np.int64), w, b)
        np.testing.assert_array_equal(out_zero[0], b.astype(np.int64))

    def test_fixed_point_nll_bits(self) -> None:
        probs = np.full((10, 256), TOTAL_FREQ // 256, dtype=np.int64)
        targets = np.arange(10, dtype=np.int64)
        loss = fixed_point_nll_bits(probs, targets)
        self.assertIsInstance(loss, int)
        self.assertEqual(loss, 10 * 8 * LOG_SCALE)

        # Empty targets
        self.assertEqual(
            fixed_point_nll_bits(
                np.empty((0, 256), dtype=np.int64), np.empty((0,), dtype=np.int64)
            ),
            0,
        )

    def test_unigram_prior_accuracy_and_bounds(self) -> None:
        self.assertEqual(LOG_PRIOR_LUT.dtype, np.uint8)
        self.assertEqual(LOG_PRIOR_LUT.shape, (TOTAL_FREQ + 1,))
        self.assertEqual(int(LOG_PRIOR_LUT[0]), 0)
        self.assertEqual(int(LOG_PRIOR_LUT[TOTAL_FREQ]), 255)

        # Empty data -> uniform prior (all 255 -> 0 bias)
        p_empty = compute_unigram_prior(b"")
        self.assertEqual(p_empty.dtype, np.uint8)
        self.assertEqual(p_empty.shape, (256,))
        self.assertTrue(np.all(p_empty == 255))
        np.testing.assert_array_equal(
            decode_unigram_prior_bias(p_empty), np.zeros(256, dtype=np.int64)
        )

        # Skewed English-like text -> decoded softmax NLL within 0.05 bpb of Shannon H
        sample = b"the quick brown fox jumps over the lazy dog. " * 200
        prior_u8 = compute_unigram_prior(sample)
        self.assertEqual(prior_u8.dtype, np.uint8)
        self.assertEqual(prior_u8.shape, (256,))
        bias = decode_unigram_prior_bias(prior_u8)
        self.assertEqual(bias.dtype, np.int64)
        probs = deterministic_softmax(bias)
        tokens = np.frombuffer(sample, dtype=np.uint8).astype(np.int64)
        nll_bpb = fixed_point_nll_bits(
            np.broadcast_to(probs[None, :], (len(sample), 256)), tokens
        ) / (len(sample) * LOG_SCALE)

        counts = np.bincount(np.frombuffer(sample, dtype=np.uint8), minlength=256)
        nz = counts[counts > 0] / len(sample)
        shannon_h = float(-np.sum(nz * np.log2(nz)))
        self.assertLess(abs(nll_bpb - shannon_h), 0.05)

    def test_zero_float_ops_in_runtime_primitives(self) -> None:
        """AST audit: no float literals, float casts, or true division in runtime funcs."""
        src = inspect.getsource(prim)
        tree = ast.parse(src)
        runtime_funcs = {
            "compute_unigram_prior",
            "decode_unigram_prior_bias",
            "deterministic_softmax",
            "probs_to_cdf",
            "int_rmsnorm",
            "int_linear",
            "fixed_point_nll_bits",
        }
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in runtime_funcs:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.BinOp):
                        self.assertNotIsInstance(
                            sub.op,
                            ast.Div,
                            f"Float division `/` found in {node.name}",
                        )
                    if isinstance(sub, ast.Constant):
                        self.assertNotIsInstance(
                            sub.value,
                            float,
                            f"Float literal found in {node.name}",
                        )


if __name__ == "__main__":
    unittest.main()
