"""Comprehensive tests for sas_compressor.coder."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import pytest

from sas_compressor.coder import (
    BATCH_STEP_RECORD_BYTES,
    MAGIC,
    PROB_BITS,
    STEP_RECORD_BYTES,
    TOTAL_FREQ,
    VERSION,
    RangeDecoder,
    RangeEncoder,
    pack_bitstream,
    unpack_bitstream,
)


def _probs_to_cdf(probs: np.ndarray) -> np.ndarray:
    """Build a valid 14-bit CDF of shape (257,) from integer probabilities."""
    assert probs.shape == (256,)
    assert int(probs.sum()) == TOTAL_FREQ
    assert int(probs.min()) >= 1
    cdf = np.empty(257, dtype=np.int64)
    cdf[0] = 0
    np.cumsum(probs, out=cdf[1:])
    return cdf


def _uniform_cdf() -> np.ndarray:
    probs = np.full(256, TOTAL_FREQ // 256, dtype=np.int64)
    return _probs_to_cdf(probs)


def _skewed_cdf(dominant_symbol: int) -> np.ndarray:
    probs = np.ones(256, dtype=np.int64)
    probs[dominant_symbol] = TOTAL_FREQ - 255
    return _probs_to_cdf(probs)


def _random_cdf(rng: np.random.Generator) -> np.ndarray:
    weights = rng.integers(1, 500, size=256, dtype=np.int64)
    extra = TOTAL_FREQ - 256
    total_w = int(weights.sum())
    probs = np.ones(256, dtype=np.int64)
    add = (weights * extra) // total_w
    probs += add
    remainder = TOTAL_FREQ - int(probs.sum())
    probs[int(np.argmax(weights))] += remainder
    return _probs_to_cdf(probs)


def _roundtrip(symbols: list[int], cdfs: list[np.ndarray]) -> bytes:
    enc = RangeEncoder()
    for sym, cdf in zip(symbols, cdfs):
        enc.encode_symbol(cdf, sym)
    payload = enc.finish()

    dec = RangeDecoder(payload)
    decoded = [dec.decode_symbol(cdf) for cdf in cdfs]
    assert decoded == symbols
    return payload


def test_constants() -> None:
    assert PROB_BITS == 14
    assert TOTAL_FREQ == 16384
    assert MAGIC == b"SASP"
    assert VERSION == 5
    assert BATCH_STEP_RECORD_BYTES == 8
    assert STEP_RECORD_BYTES == 8


def test_empty_stream() -> None:
    enc = RangeEncoder()
    payload = enc.finish()
    assert payload == b""
    assert enc.finish() == b""  # idempotent
    dec = RangeDecoder(payload)
    empty_out = dec.decode_symbols(np.empty((0, 257), dtype=np.int64))
    assert empty_out.shape == (0,)
    assert empty_out.dtype == np.int64


@pytest.mark.parametrize("symbol", [0, 1, 127, 128, 254, 255])
def test_single_symbol_uniform_and_skewed(symbol: int) -> None:
    _roundtrip([symbol], [_uniform_cdf()])
    _roundtrip([symbol], [_skewed_cdf(symbol)])
    _roundtrip([symbol], [_skewed_cdf((symbol + 1) % 256)])


def test_uniform_cdf_long_stream() -> None:
    rng = np.random.Generator(np.random.PCG64(12345))
    symbols = [int(x) for x in rng.integers(0, 256, size=1500)]
    cdf = _uniform_cdf()
    payload = _roundtrip(symbols, [cdf] * len(symbols))
    # Uniform 8-bit symbols should encode to ~1 byte per symbol (+ small framing overhead)
    assert len(payload) <= len(symbols) + 8


def test_extremely_skewed_cdfs() -> None:
    # Dominant symbol with freq = 16384 - 255, rare symbols with freq = 1
    cdf_dom0 = _skewed_cdf(0)
    cdf_dom255 = _skewed_cdf(255)

    symbols_a = [0] * 400 + [255, 1, 127, 254] + [0] * 400 + [128]
    _roundtrip(symbols_a, [cdf_dom0] * len(symbols_a))

    symbols_b = [255] * 400 + [0, 1, 127, 254] + [255] * 400 + [0]
    _roundtrip(symbols_b, [cdf_dom255] * len(symbols_b))

    # All rare symbols (freq=1 each)
    symbols_rare = list(range(1, 256))
    _roundtrip(symbols_rare, [cdf_dom0] * len(symbols_rare))


def test_alternating_extreme_cdfs() -> None:
    """Switch dominant symbol every step to stress carry propagation and renormalization."""
    cdfs: list[np.ndarray] = []
    symbols: list[int] = []
    for i in range(1000):
        dom = 0 if (i % 2 == 0) else 255
        cdfs.append(_skewed_cdf(dom))
        if i % 17 == 0:
            symbols.append(255 - dom)
        elif i % 13 == 0:
            symbols.append(128)
        else:
            symbols.append(dom)
    _roundtrip(symbols, cdfs)


def test_random_dynamic_cdfs_long_stream() -> None:
    rng = np.random.Generator(np.random.PCG64(987654321))
    n = 2500
    cdfs = [_random_cdf(rng) for _ in range(n)]
    symbols = [int(x) for x in rng.integers(0, 256, size=n)]
    _roundtrip(symbols, cdfs)


def test_batch_and_single_interoperability() -> None:
    """encode_symbols/decode_symbols must produce bit-identical streams to single-symbol API."""
    rng = np.random.Generator(np.random.PCG64(777))
    n = 1024
    cdfs_2d = np.stack([_random_cdf(rng) for _ in range(n)], axis=0)
    syms = rng.integers(0, 256, size=n, dtype=np.int64)

    # Encode via batch, decode via batch
    enc_b = RangeEncoder()
    enc_b.encode_symbols(cdfs_2d[:500], syms[:500])
    enc_b.encode_symbols(cdfs_2d[500:], syms[500:])
    payload_b = enc_b.finish()

    # Encode via single-symbol
    enc_s = RangeEncoder()
    for i in range(n):
        enc_s.encode_symbol(cdfs_2d[i], int(syms[i]))
    payload_s = enc_s.finish()

    assert payload_b == payload_s

    # Decode via batch in chunks
    dec_b = RangeDecoder(payload_b)
    out1 = dec_b.decode_symbols(cdfs_2d[:300])
    out2 = dec_b.decode_symbols(cdfs_2d[300:])
    assert np.array_equal(np.concatenate([out1, out2]), syms)

    # Decode via single-symbol from batch-encoded payload
    dec_s = RangeDecoder(payload_b)
    out_s = np.array([dec_s.decode_symbol(cdfs_2d[i]) for i in range(n)], dtype=np.int64)
    assert np.array_equal(out_s, syms)


def test_one_million_symbols_roundtrip_and_speed() -> None:
    """Verify exact lossless round-trip and high throughput on 1,048,576 symbols."""
    n_total = 1_048_576
    batch_size = 1024
    n_batches = n_total // batch_size

    # Pre-generate 16 distinct skewed/mixed CDFs to tile across 1024-symbol batches
    rng = np.random.Generator(np.random.PCG64(20261128))
    cdf_pool = np.stack(
        [_skewed_cdf(i * 16) if i % 2 == 0 else _random_cdf(rng) for i in range(16)],
        axis=0,
    )
    batch_cdfs = np.tile(cdf_pool, (batch_size // 16, 1))  # shape (1024, 257)
    all_syms = rng.integers(0, 256, size=(n_batches, batch_size), dtype=np.int64)

    t0 = time.perf_counter()
    enc = RangeEncoder()
    for b in range(n_batches):
        enc.encode_symbols(batch_cdfs, all_syms[b])
    payload = enc.finish()
    t_enc = time.perf_counter() - t0

    t1 = time.perf_counter()
    dec = RangeDecoder(payload)
    decoded_batches = [dec.decode_symbols(batch_cdfs) for _ in range(n_batches)]
    t_dec = time.perf_counter() - t1

    decoded = np.stack(decoded_batches, axis=0)
    assert np.array_equal(decoded, all_syms)
    # 1M symbols should comfortably encode and decode in well under 15 seconds total
    assert t_enc + t_dec < 15.0, f"Too slow: enc={t_enc:.2f}s, dec={t_dec:.2f}s"


def test_compression_ratio_near_shannon_entropy() -> None:
    """Encoding a skewed distribution should achieve close to its Shannon entropy."""
    probs = np.ones(256, dtype=np.int64)
    remaining = TOTAL_FREQ - 252
    probs[0] = (remaining * 70) // 100
    probs[1] = (remaining * 20) // 100
    probs[2] = (remaining * 7) // 100
    probs[3] = remaining - probs[0] - probs[1] - probs[2]
    cdf = _probs_to_cdf(probs)

    rng = np.random.Generator(np.random.PCG64(2026))
    n = 4000
    draws = rng.integers(0, TOTAL_FREQ, size=n)
    symbols = [int(np.searchsorted(cdf, int(d), side="right")) - 1 for d in draws]

    payload = _roundtrip(symbols, [cdf] * n)

    ideal_bits = sum(-math.log2(int(probs[s]) / TOTAL_FREQ) for s in symbols)
    actual_bits = len(payload) * 8

    assert actual_bits < ideal_bits * 1.01 + 64
    assert len(payload) < n // 3


def test_encoder_rejects_post_finish_and_bad_inputs() -> None:
    cdf = _uniform_cdf()
    enc = RangeEncoder()
    enc.encode_symbol(cdf, 42)
    enc.finish()
    with pytest.raises(RuntimeError):
        enc.encode_symbol(cdf, 42)
    with pytest.raises(RuntimeError):
        enc.encode_symbols(cdf[None, :], np.array([42], dtype=np.int64))

    enc2 = RangeEncoder()
    with pytest.raises(ValueError):
        enc2.encode_symbol(cdf, -1)
    with pytest.raises(ValueError):
        enc2.encode_symbol(cdf, 256)

    bad_cdf = cdf.copy()
    bad_cdf[11] = bad_cdf[10]
    with pytest.raises(ValueError):
        enc2.encode_symbol(bad_cdf, 10)


@dataclass(frozen=True)
class _DummyConfig:
    vocab_size: int = 256
    d_model: int = 32
    n_heads: int = 2
    d_ff: int = 64
    n_layers: int = 2
    context_len: int = 32
    init_seed: int = 42


@dataclass(frozen=True)
class _DummyBatchStep:
    master_seed: int
    sign_mask: int
    scale: int
    group: int
    mode: int


def test_pack_and_unpack_bitstream_roundtrip() -> None:
    cfg = _DummyConfig(
        vocab_size=256,
        d_model=48,
        n_heads=4,
        d_ff=96,
        n_layers=3,
        context_len=64,
        init_seed=1337,
    )
    steps = [
        _DummyBatchStep(master_seed=1000, sign_mask=0x0001, scale=8, group=0, mode=0),
        _DummyBatchStep(master_seed=1001, sign_mask=0xA55A, scale=16, group=1, mode=1),
        _DummyBatchStep(master_seed=1002, sign_mask=0xFFFF, scale=64, group=0, mode=2),
    ]
    payload = b"\x01\x02\x03\xff\x00\xab"

    blob = pack_bitstream(1234, cfg, steps, payload)
    assert blob[:4] == MAGIC
    assert blob[4] == VERSION

    orig_len, cfg_dict, step_dicts, unpacked_payload, unigram_prior = unpack_bitstream(blob)
    assert orig_len == 1234
    assert unigram_prior is None
    assert cfg_dict == {
        "vocab_size": 256,
        "d_model": 48,
        "n_heads": 4,
        "d_ff": 96,
        "n_layers": 3,
        "context_len": 64,
        "init_seed": 1337,
    }
    assert step_dicts == [
        {"master_seed": 1000, "sign_mask": 0x0001, "scale": 8, "group": 0, "mode": 0},
        {"master_seed": 1001, "sign_mask": 0xA55A, "scale": 16, "group": 1, "mode": 1},
        {"master_seed": 1002, "sign_mask": 0xFFFF, "scale": 64, "group": 0, "mode": 2},
    ]
    assert unpacked_payload == payload

    blob2 = pack_bitstream(orig_len, cfg_dict, step_dicts, unpacked_payload)
    assert blob2 == blob

    # Verify BATCH_STEP_RECORD_BYTES matches exact serialized step overhead (8 bytes/step)
    blob_zero_steps = pack_bitstream(orig_len, cfg_dict, [], unpacked_payload)
    assert len(blob) - len(blob_zero_steps) == len(steps) * BATCH_STEP_RECORD_BYTES


def test_pack_and_unpack_bitstream_with_unigram_prior() -> None:
    cfg = _DummyConfig()
    steps = [_DummyBatchStep(master_seed=42, sign_mask=0x0102, scale=4, group=1, mode=2)]
    payload = b"\xde\xad\xbe\xef"
    prior = np.arange(256, dtype=np.uint8)

    blob_without = pack_bitstream(512, cfg, steps, payload)
    blob_with = pack_bitstream(512, cfg, steps, payload, unigram_prior=prior)
    assert len(blob_with) == len(blob_without) + 256

    orig_len, cfg_dict, step_dicts, unpacked_payload, unpacked_prior = unpack_bitstream(blob_with)
    assert orig_len == 512
    assert cfg_dict["init_seed"] == 42
    assert step_dicts == [
        {"master_seed": 42, "sign_mask": 0x0102, "scale": 4, "group": 1, "mode": 2}
    ]
    assert unpacked_payload == payload
    assert unpacked_prior is not None
    assert unpacked_prior.shape == (256,)
    assert unpacked_prior.dtype == np.uint8
    assert np.array_equal(unpacked_prior, prior)

    # Invalid prior shape or dtype must raise ValueError
    with pytest.raises(ValueError, match="unigram_prior"):
        pack_bitstream(512, cfg, steps, payload, unigram_prior=np.zeros(128, dtype=np.uint8))
    with pytest.raises(ValueError, match="unigram_prior"):
        pack_bitstream(512, cfg, steps, payload, unigram_prior=np.zeros(256, dtype=np.int64))


def test_pack_and_unpack_bitstream_empty() -> None:
    cfg = _DummyConfig()
    blob = pack_bitstream(0, cfg, [], b"")
    orig_len, cfg_dict, step_dicts, payload, unigram_prior = unpack_bitstream(blob)
    assert orig_len == 0
    assert cfg_dict["init_seed"] == 42
    assert step_dicts == []
    assert payload == b""
    assert unigram_prior is None


def test_unpack_bitstream_error_handling() -> None:
    cfg = _DummyConfig()
    valid = pack_bitstream(10, cfg, [_DummyBatchStep(1, 0x0001, 4, 0, 0)], b"hello")

    bad_magic = b"NOPE" + valid[4:]
    with pytest.raises(ValueError, match="magic"):
        unpack_bitstream(bad_magic)

    bad_version = valid[:4] + bytes([VERSION + 1]) + valid[5:]
    with pytest.raises(ValueError, match="version"):
        unpack_bitstream(bad_version)

    # Invalid prior flag byte (at header offset 25)
    bad_flag = valid[:25] + b"\x02" + valid[26:]
    with pytest.raises(ValueError, match="prior flag"):
        unpack_bitstream(bad_flag)

    # Truncated prior
    trunc_prior = valid[:25] + b"\x01" + b"\x00" * 10
    with pytest.raises(ValueError, match="truncated"):
        unpack_bitstream(trunc_prior)

    with pytest.raises(ValueError):
        unpack_bitstream(b"SASP")

    with pytest.raises(ValueError, match="mismatch"):
        unpack_bitstream(valid[:-1])

    with pytest.raises(ValueError, match="mismatch"):
        unpack_bitstream(valid + b"\x00")
