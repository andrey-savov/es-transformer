"""End-to-end lossless round-trip, determinism, batch seed replay, and v5 ES tests."""

from __future__ import annotations

import numpy as np
import pytest

from sas_compressor.benchmark import shannon_byte_entropy
from sas_compressor.codec import compress, compress_with_stats, decompress
from sas_compressor.coder import (
    BATCH_STEP_RECORD_BYTES,
    VERSION,
    pack_bitstream,
    unpack_bitstream,
)
from sas_compressor.model import SASPConfig, SASPModel
from sas_compressor.optimizer import OptimizerConfig, optimize_model
from sas_compressor.perturbations import (
    GROUP_BODY,
    GROUP_HEAD,
    MODE_COARSE_SPARSE,
    MODE_MEDIUM_SPARSE,
    MODE_ULTRA_SPARSE,
    BatchStepRecord,
    apply_batch_step,
    encode_sign_mask,
)
from sas_compressor.primitives import (
    LOG_SCALE,
    TOTAL_FREQ,
    compute_unigram_prior,
    probs_to_cdf,
)


def _fast_opt_config(max_steps: int = 3) -> OptimizerConfig:
    return OptimizerConfig(max_steps=max_steps, eval_max_bytes=256)


def _pseudo_random_bytes(length: int = 128, seed: int = 12345) -> bytes:
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.integers(0, 256, size=length, dtype=np.uint8).tobytes()


ROUNDTRIP_CASES: list[tuple[str, bytes]] = [
    ("empty", b""),
    ("single_byte", b"a"),
    ("all_zeros_64", b"\x00" * 64),
    ("all_0xff_64", b"\xff" * 64),
    ("repetitive_ascii", b"the quick brown fox " * 8),
    (
        "structured_json",
        b'{"items":[{"k":"alpha","v":1},{"k":"beta","v":2},{"k":"gamma","v":3}]}',
    ),
    ("pseudo_random_128", _pseudo_random_bytes(128, seed=12345)),
]


@pytest.mark.parametrize("name,payload", ROUNDTRIP_CASES, ids=[c[0] for c in ROUNDTRIP_CASES])
def test_exact_lossless_roundtrip(name: str, payload: bytes) -> None:
    blob = compress(payload, opt_config=_fast_opt_config(max_steps=3))
    recovered = decompress(blob)
    assert recovered == payload, f"Round-trip mismatch for {name}"


def test_default_config_roundtrip() -> None:
    payload = b"default config round-trip test " * 3
    blob = compress(payload, opt_config=_fast_opt_config(max_steps=4))
    assert decompress(blob) == payload


def test_compression_determinism() -> None:
    payload = b"deterministic compression check 0123456789 " * 4
    opt = _fast_opt_config(max_steps=4)
    blob1 = compress(payload, opt_config=opt)
    blob2 = compress(payload, opt_config=opt)
    assert blob1 == blob2
    assert decompress(blob1) == payload


def test_winning_seed_replay_bit_exact() -> None:
    payload = b"replay winning seeds identically! " * 4
    cfg = SASPConfig()
    opt = _fast_opt_config(max_steps=5)

    encoder_model = SASPModel(cfg)
    prior_u8 = compute_unigram_prior(payload)
    encoder_model.set_unigram_prior(prior_u8)
    result = optimize_model(encoder_model, payload, opt)

    blob, stats = compress_with_stats(payload, model_config=cfg, opt_config=opt)
    orig_len, config_dict, step_dicts, _, unpacked_prior = unpack_bitstream(blob)
    assert orig_len == len(payload)
    assert unpacked_prior is not None
    assert unpacked_prior.shape == (256,) and unpacked_prior.dtype == np.uint8
    assert np.array_equal(unpacked_prior, prior_u8)
    assert len(step_dicts) == len(result.accepted_steps) == len(stats.accepted_steps)

    replay_model = SASPModel(SASPConfig(**config_dict))
    replay_model.set_unigram_prior(unpacked_prior)
    for step_dict in step_dicts:
        apply_batch_step(replay_model, BatchStepRecord(**step_dict))

    assert list(encoder_model.params.keys()) == list(replay_model.params.keys())
    for key in encoder_model.params:
        w_enc = encoder_model.params[key]
        w_rep = replay_model.params[key]
        assert w_enc.dtype == np.int8
        assert w_rep.dtype == np.int8
        assert np.array_equal(w_enc, w_rep), f"Weight mismatch after replay on '{key}'"


def test_batch_seed_replay_across_groups_and_modes() -> None:
    """Batch Seed Replay Test: bit-exact int8 weight reproduction across body & head and modes 0/1/2."""
    assert VERSION == 5
    assert BATCH_STEP_RECORD_BYTES == 8

    cfg = SASPConfig()
    m1 = SASPModel(cfg)
    records = [
        BatchStepRecord(
            master_seed=1001,
            sign_mask=encode_sign_mask({0: 1, 2: -1, 5: 1}),
            scale=8,
            group=GROUP_BODY,
            mode=MODE_COARSE_SPARSE,
        ),
        BatchStepRecord(
            master_seed=1002,
            sign_mask=encode_sign_mask({1: -1, 3: 1, 6: -1, 7: 1}),
            scale=12,
            group=GROUP_BODY,
            mode=MODE_MEDIUM_SPARSE,
        ),
        BatchStepRecord(
            master_seed=1003,
            sign_mask=encode_sign_mask({0: -1, 4: 1}),
            scale=16,
            group=GROUP_BODY,
            mode=MODE_ULTRA_SPARSE,
        ),
        BatchStepRecord(
            master_seed=2001,
            sign_mask=encode_sign_mask({0: 1, 1: -1}),
            scale=4,
            group=GROUP_HEAD,
            mode=MODE_COARSE_SPARSE,
        ),
        BatchStepRecord(
            master_seed=2002,
            sign_mask=encode_sign_mask({2: 1, 7: -1}),
            scale=8,
            group=GROUP_HEAD,
            mode=MODE_MEDIUM_SPARSE,
        ),
        BatchStepRecord(
            master_seed=2003,
            sign_mask=encode_sign_mask({3: -1, 5: 1}),
            scale=16,
            group=GROUP_HEAD,
            mode=MODE_ULTRA_SPARSE,
        ),
    ]

    for rec in records:
        apply_batch_step(m1, rec)

    blob = pack_bitstream(16, cfg, records, b"\x00", unigram_prior=None)
    _, config_dict, step_dicts, _, _ = unpack_bitstream(blob)
    assert len(step_dicts) == len(records)

    m2 = SASPModel(SASPConfig(**config_dict))
    for step_dict in step_dicts:
        apply_batch_step(m2, BatchStepRecord(**step_dict))

    for key in m1.params:
        assert m2.params[key].dtype == np.int8
        assert int(m2.params[key].min()) >= -127
        assert int(m2.params[key].max()) <= 127
        assert np.array_equal(m1.params[key], m2.params[key]), f"Replay mismatch on '{key}'"


def test_4kib_multi_chunk_lossless_roundtrip_all_modes_and_groups() -> None:
    """4 KiB multi-chunk lossless round-trip exercising both body/head groups and modes."""
    payload = (b"ABCD1234-sasp-v5-mini-batch-test-" * 130)[:4096]
    assert len(payload) == 4096

    opt = OptimizerConfig(max_steps=10, eval_max_bytes=512)
    blob, res = compress_with_stats(payload, opt_config=opt)
    recovered = decompress(blob)
    assert recovered == payload

    orig_len, _, step_dicts, _, unpacked_prior = unpack_bitstream(blob)
    assert orig_len == 4096
    assert unpacked_prior is not None
    assert len(step_dicts) == len(res.accepted_steps)


def test_zero_float_inference_and_int8_bounds() -> None:
    cfg = SASPConfig()
    model = SASPModel(cfg)
    payload = b"zero float check for SAS-P transformer"

    optimize_model(model, payload, _fast_opt_config(max_steps=3))

    for key, w in model.params.items():
        assert w.dtype == np.int8, f"Param '{key}' dtype is {w.dtype}, expected int8"
        assert int(w.min()) >= -127, f"Param '{key}' min {w.min()} < -127"
        assert int(w.max()) <= 127, f"Param '{key}' max {w.max()} > 127"

    tokens = np.frombuffer(payload[: cfg.context_len], dtype=np.uint8).astype(np.int64)
    logits = model.forward_logits(tokens)
    probs = model.predict_probs(tokens)
    cdf_empty = model.predict_next_cdf(np.empty(0, dtype=np.int64))
    cdf_ctx = model.predict_next_cdf(tokens)

    assert np.issubdtype(logits.dtype, np.integer)
    assert np.issubdtype(probs.dtype, np.integer)
    assert np.issubdtype(cdf_empty.dtype, np.integer)
    assert np.issubdtype(cdf_ctx.dtype, np.integer)

    assert cdf_empty.shape == (cfg.vocab_size + 1,)
    assert int(cdf_empty[0]) == 0 and int(cdf_empty[-1]) == TOTAL_FREQ
    assert np.all(np.diff(cdf_empty) >= 1)

    assert cdf_ctx.shape == (cfg.vocab_size + 1,)
    assert int(cdf_ctx[0]) == 0 and int(cdf_ctx[-1]) == TOTAL_FREQ
    assert np.all(np.diff(cdf_ctx) >= 1)


def test_evaluate_sequence_loss_matches_predict_next_cdf() -> None:
    cfg = SASPConfig(context_len=16)
    model = SASPModel(cfg)
    payload = b"alignment check between batched eval and autoregressive decode 12345"

    _, probs_per_byte = model.evaluate_sequence_loss(payload)
    arr = np.frombuffer(payload, dtype=np.uint8).astype(np.int64)

    for i in range(len(payload)):
        start = (i // cfg.context_len) * cfg.context_len
        cdf_auto = model.predict_next_cdf(arr[start:i])
        cdf_eval = probs_to_cdf(probs_per_byte[i])
        assert np.array_equal(cdf_auto, cdf_eval), f"CDF mismatch at byte position {i}"


def test_multi_block_and_tail_roundtrip() -> None:
    rng = np.random.Generator(np.random.PCG64(999))
    # 4115 bytes = 128 full 32-byte blocks + 19-byte partial tail
    payload = rng.integers(0, 256, size=4115, dtype=np.uint8).tobytes()
    blob = compress(payload, opt_config=_fast_opt_config(max_steps=2))
    assert decompress(blob) == payload


def test_shannon_byte_entropy() -> None:
    assert shannon_byte_entropy(b"") == 0.0
    assert shannon_byte_entropy(b"\x42" * 64) == 0.0
    assert shannon_byte_entropy(bytes(range(256))) == pytest.approx(8.0, abs=1e-12)

    repetitive = b"ABCD1234" * 256
    raw_h = shannon_byte_entropy(repetitive)
    assert raw_h == pytest.approx(3.0, abs=1e-12)

    blob = compress(repetitive, opt_config=_fast_opt_config(max_steps=2))
    _, _, _, range_payload, _ = unpack_bitstream(blob)

    assert shannon_byte_entropy(blob) > raw_h
    assert shannon_byte_entropy(range_payload) > raw_h


def test_group_isolation_and_mdl_prefix() -> None:
    cfg = SASPConfig()
    base_model = SASPModel(cfg)
    assert len(base_model.body_matrix_names()) == 9
    assert len(base_model.head_matrix_names()) == 2
    assert set(base_model.body_matrix_names()).isdisjoint(base_model.head_matrix_names())

    # On a 1-byte payload, post-search optimal MDL prefix commits 0 seeds
    _, res_tiny = compress_with_stats(b"a", opt_config=_fast_opt_config(max_steps=3))
    assert len(res_tiny.accepted_steps) == 0

    # On a 2 KiB repetitive payload, committed MDL <= baseline MDL
    payload = b"ABCD1234-sasp-pattern-" * 100
    opt = OptimizerConfig(max_steps=6, eval_max_bytes=512)
    blob, res = compress_with_stats(payload, opt_config=opt)
    assert decompress(blob) == payload

    eval_len = min(len(payload), 512)
    committed_mdl = (
        res.final_loss * len(payload)
        + len(res.accepted_steps) * BATCH_STEP_RECORD_BYTES * 8 * LOG_SCALE * eval_len
    )
    baseline_mdl = res.initial_loss * len(payload)
    assert committed_mdl <= baseline_mdl


def test_nonzero_perturbation_sensitivity() -> None:
    """Each mode (0, 1, 2) at group init scale must change predictions on >=95% of random seeds."""
    cfg = SASPConfig()
    base_model = SASPModel(cfg)
    blocks = np.arange(256, dtype=np.int64).reshape(8, cfg.context_len)
    probs_before = base_model.predict_block_probs_batch(blocks)

    mask_one = encode_sign_mask({0: 1})
    num_seeds = 40
    for mode in (MODE_COARSE_SPARSE, MODE_MEDIUM_SPARSE, MODE_ULTRA_SPARSE):
        nonzero = 0
        for s in range(num_seeds):
            m = base_model.clone()
            group = GROUP_BODY if (s % 5 != 0) else GROUP_HEAD
            scale = 8 if group == GROUP_BODY else 4
            apply_batch_step(
                m,
                BatchStepRecord(
                    master_seed=10000 + mode * 1000 + s,
                    sign_mask=mask_one,
                    scale=scale,
                    group=group,
                    mode=mode,
                ),
            )
            probs_after = m.predict_block_probs_batch(blocks)
            if bool(np.any(probs_after != probs_before)):
                nonzero += 1
        assert nonzero >= 38, f"mode {mode} sensitivity {nonzero}/{num_seeds} < 95%"


def test_anti_truncation_doubles_scale() -> None:
    """When all probes tie best_loss (zero-delta), scale must double, never halve."""

    class _FlatLossModel:
        def __init__(self) -> None:
            self.config = SASPConfig()
            self.params = {
                "body_w": np.zeros((8, 8), dtype=np.int8),
                "head_w": np.zeros((8, 8), dtype=np.int8),
            }

        def body_matrix_names(self) -> list[str]:
            return ["body_w"]

        def head_matrix_names(self) -> list[str]:
            return ["head_w"]

        def clone(self) -> "_FlatLossModel":
            m = _FlatLossModel()
            for k, v in self.params.items():
                m.params[k] = v.copy()
            return m

        def evaluate_sequence_loss(self, data: bytes) -> tuple[int, np.ndarray]:
            return 100_000, np.empty((len(data), 256), dtype=np.int64)

    model = _FlatLossModel()
    opt = OptimizerConfig(
        max_steps=5,
        init_scale=4,
        min_scale=1,
        max_scale=32,
        groups=(GROUP_BODY,),
        body_prob_pct=100,
    )
    res = optimize_model(model, b"x" * 64, opt)

    assert len(res.trajectory) == 5
    assert all(e.zero_delta for e in res.trajectory)
    assert all(not e.accepted for e in res.trajectory)
    mode0_scales = [e.scale for e in res.trajectory if e.mode == 0]
    assert len(mode0_scales) >= 2
    for prev_s, next_s in zip(mode0_scales, mode0_scales[1:]):
        assert next_s == min(opt.max_scale, prev_s * 2)
