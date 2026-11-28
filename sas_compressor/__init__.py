"""Deterministic integer-only SAS-P Transformer compressor package."""

from .primitives import (
    EXP_LUT,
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
from .model import SASPConfig, SASPModel

__all__ = [
    "Q7",
    "Q8",
    "Q12",
    "Q14",
    "PROB_BITS",
    "TOTAL_FREQ",
    "LOG_SCALE",
    "EXP_LUT",
    "LOG2_LUT",
    "LOG_PRIOR_LUT",
    "compute_unigram_prior",
    "decode_unigram_prior_bias",
    "deterministic_softmax",
    "probs_to_cdf",
    "int_rmsnorm",
    "int_linear",
    "fixed_point_nll_bits",
    "SASPConfig",
    "SASPModel",
]
