"""End-to-end neural lossless codec using integer-only SAS-P Transformer + ES + Range Coding."""

from __future__ import annotations

import numpy as np

from sas_compressor.coder import (
    RangeDecoder,
    RangeEncoder,
    pack_bitstream,
    unpack_bitstream,
)
from sas_compressor.model import SASPConfig, SASPModel
from sas_compressor.optimizer import (
    OptimizationResult,
    OptimizerConfig,
    optimize_model,
)
from sas_compressor.perturbations import BatchStepRecord, apply_batch_step
from sas_compressor.primitives import compute_unigram_prior, probs_to_cdf

_SUPER_BATCH_BLOCKS: int = 1024


def compress_with_stats(
    data: bytes,
    model_config: SASPConfig | None = None,
    opt_config: OptimizerConfig | None = None,
) -> tuple[bytes, OptimizationResult]:
    """Compress raw bytes with SAS-P + ES optimization and return (bitstream, stats).

    Single source of truth for weight updates:
    - Optimization mutates ``model`` strictly via ``apply_perturbation``.
    - Only accepted winning ``StepRecord`` entries are serialized into the bitstream.
    - Decompression replays those exact ``StepRecord`` entries on a fresh ``SASPModel``
      via ``apply_perturbation``.

    Uses batched non-overlapping blocks of length ``context_len`` with interleaved
    position coding via ``step_probs_batch`` + exact integer KV-cache so 1 MB+
    streams encode and decode rapidly and bit-identically.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"data must be bytes-like, got {type(data).__name__}")
    raw = bytes(data)

    cfg = model_config if model_config is not None else SASPConfig()
    model = SASPModel(cfg)

    if len(raw) == 0:
        empty_result = OptimizationResult(
            accepted_steps=[],
            trajectory=[],
            initial_loss=0,
            final_loss=0,
        )
        encoder = RangeEncoder()
        payload = encoder.finish()
        blob = pack_bitstream(0, model.config, [], payload)
        return blob, empty_result

    prior_u8 = compute_unigram_prior(raw)
    model.set_unigram_prior(prior_u8)

    result = optimize_model(model, raw, opt_config)

    arr = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)
    ctx_len = model.config.context_len
    num_full = len(arr) // ctx_len
    rem = len(arr) % ctx_len

    encoder = RangeEncoder()

    if num_full > 0:
        full_blocks = arr[: num_full * ctx_len].reshape(num_full, ctx_len)
        for start in range(0, num_full, _SUPER_BATCH_BLOCKS):
            batch = full_blocks[start : start + _SUPER_BATCH_BLOCKS]
            b_size = batch.shape[0]
            kv_cache = model.init_kv_cache(b_size)
            prev_tokens = None
            for pos in range(ctx_len):
                probs = model.step_probs_batch(prev_tokens, pos, kv_cache)
                cdfs = probs_to_cdf(probs)
                syms = batch[:, pos]
                encoder.encode_symbols(cdfs, syms)
                prev_tokens = syms

    if rem > 0:
        tail = arr[num_full * ctx_len :].reshape(1, rem)
        kv_cache = model.init_kv_cache(1)
        prev_tokens = None
        for pos in range(rem):
            probs = model.step_probs_batch(prev_tokens, pos, kv_cache)
            cdfs = probs_to_cdf(probs)
            syms = tail[:, pos]
            encoder.encode_symbols(cdfs, syms)
            prev_tokens = syms

    payload = encoder.finish()
    blob = pack_bitstream(
        len(raw),
        model.config,
        result.accepted_steps,
        payload,
        unigram_prior=prior_u8,
    )
    return blob, result


def compress(
    data: bytes,
    model_config: SASPConfig | None = None,
    opt_config: OptimizerConfig | None = None,
) -> bytes:
    """Compress raw bytes into a self-contained deterministic SAS-P bitstream."""
    blob, _ = compress_with_stats(data, model_config=model_config, opt_config=opt_config)
    return blob


def decompress(blob: bytes) -> bytes:
    """Decompress a SAS-P bitstream back to exact original bytes."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError(f"blob must be bytes-like, got {type(blob).__name__}")

    original_len, config_dict, step_dicts, payload, unigram_prior = unpack_bitstream(
        bytes(blob)
    )

    if original_len == 0:
        return b""

    model = SASPModel(SASPConfig(**config_dict))
    model.set_unigram_prior(unigram_prior)
    for step_dict in step_dicts:
        apply_batch_step(model, BatchStepRecord(**step_dict))

    decoder = RangeDecoder(payload)
    ctx_len = model.config.context_len
    num_full = original_len // ctx_len
    rem = original_len % ctx_len
    decoded = np.empty(original_len, dtype=np.uint8)

    if num_full > 0:
        full_out = decoded[: num_full * ctx_len].reshape(num_full, ctx_len)
        for start in range(0, num_full, _SUPER_BATCH_BLOCKS):
            end = start + _SUPER_BATCH_BLOCKS
            if end > num_full:
                end = num_full
            b_size = end - start
            kv_cache = model.init_kv_cache(b_size)
            prev_tokens = None
            for pos in range(ctx_len):
                probs = model.step_probs_batch(prev_tokens, pos, kv_cache)
                cdfs = probs_to_cdf(probs)
                syms = decoder.decode_symbols(cdfs)
                full_out[start:end, pos] = syms.astype(np.uint8)
                prev_tokens = syms

    if rem > 0:
        tail_out = decoded[num_full * ctx_len :]
        kv_cache = model.init_kv_cache(1)
        prev_tokens = None
        for pos in range(rem):
            probs = model.step_probs_batch(prev_tokens, pos, kv_cache)
            cdfs = probs_to_cdf(probs)
            syms = decoder.decode_symbols(cdfs)
            tail_out[pos] = syms[0]
            prev_tokens = syms

    return decoded.tobytes()
