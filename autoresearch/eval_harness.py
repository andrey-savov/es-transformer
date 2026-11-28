"""Immutable fixed-budget evaluation harness for autoresearch on SAS-P compressor.

Measures true end-to-end Minimum Description Length bits/byte (`total_mdl_bpb`)
averaged across the 4 deterministic datasets (`repetitive`, `json_records`,
`english_text`, `mixed_binary`) under a fixed wall-clock budget per dataset.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from sas_compressor.benchmark import _unigram_only_bytes, build_test_payloads
from sas_compressor.codec import compress, compress_with_stats, decompress
from sas_compressor.coder import unpack_bitstream
from sas_compressor.optimizer import OptimizerConfig

STAGE_SPECS: dict[int, dict[str, int | float | str]] = {
    1: {
        "stage": 1,
        "name": "Fast Screen",
        "input_bytes": 32768,
        "budget_s": 10,
        "opt_budget_s": 8.0,
    },
    2: {
        "stage": 2,
        "name": "Mid Validation",
        "input_bytes": 262144,
        "budget_s": 25,
        "opt_budget_s": 20.0,
    },
    3: {
        "stage": 3,
        "name": "Full Scale",
        "input_bytes": 1048576,
        "budget_s": 60,
        "opt_budget_s": 48.0,
    },
}

DATASET_ORDER: tuple[str, ...] = (
    "repetitive",
    "json_records",
    "english_text",
    "mixed_binary",
)


def evaluate_stage(stage: int) -> dict:
    if stage not in STAGE_SPECS:
        raise ValueError(f"Unknown stage {stage}; expected one of {sorted(STAGE_SPECS)}")

    spec = STAGE_SPECS[stage]
    input_bytes = int(spec["input_bytes"])
    opt_budget_s = float(spec["opt_budget_s"])

    payload_map = dict(build_test_payloads(size=input_bytes))
    datasets_out: dict[str, dict] = {}
    total_wall_s = 0.0

    for name in DATASET_ORDER:
        raw = payload_map[name]
        raw_len = len(raw)

        uni_bytes = _unigram_only_bytes(raw)
        unigram_bpb = (uni_bytes * 8.0) / raw_len

        opt_cfg = OptimizerConfig(max_steps=100_000, time_budget_s=opt_budget_s)
        t0 = time.perf_counter()
        blob, result = compress_with_stats(raw, opt_config=opt_cfg)
        wall_s = time.perf_counter() - t0
        total_wall_s += wall_s

        # Verify 100% lossless bit-exact round-trip
        if raw_len <= 32768:
            recovered = decompress(blob)
            if recovered != raw:
                raise AssertionError(
                    f"Full lossless round-trip failed for '{name}': "
                    f"len(raw)={raw_len}, len(recovered)={len(recovered)}"
                )
        else:
            # Verify bitstream framing + 4 KiB round-trip slice
            orig_len, _, _, _, _ = unpack_bitstream(blob)
            if orig_len != raw_len:
                raise AssertionError(
                    f"Bitstream original_len mismatch for '{name}': {orig_len} != {raw_len}"
                )
            slice_4k = raw[:4096]
            slice_opt = OptimizerConfig(max_steps=8, eval_max_bytes=1024)
            slice_blob = compress(slice_4k, opt_config=slice_opt)
            recovered_4k = decompress(slice_blob)
            if recovered_4k != slice_4k:
                raise AssertionError(f"4 KiB lossless round-trip failed for '{name}'")

        compressed_bytes = len(blob)
        total_mdl_bpb = (compressed_bytes * 8.0) / raw_len

        datasets_out[name] = {
            "raw_bytes": raw_len,
            "compressed_bytes": compressed_bytes,
            "total_mdl_bpb": round(total_mdl_bpb, 6),
            "unigram_bpb": round(unigram_bpb, 6),
            "accepted_steps": len(result.accepted_steps),
            "total_steps": len(result.trajectory),
            "wall_s": round(wall_s, 3),
        }

    mean_bpb = sum(d["total_mdl_bpb"] for d in datasets_out.values()) / len(DATASET_ORDER)

    return {
        "stage": stage,
        "input_bytes": input_bytes,
        "budget_s": int(spec["budget_s"]),
        "opt_budget_s": opt_budget_s,
        "mean_bpb": round(mean_bpb, 6),
        "total_wall_s": round(total_wall_s, 3),
        "datasets": datasets_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fixed-budget SAS-P stage evaluation.")
    parser.add_argument("--stage", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--out", type=str, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    report = evaluate_stage(args.stage)
    text = json.dumps(report, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
