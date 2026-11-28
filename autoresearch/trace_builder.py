"""Rebuild inspector/public/trace.json from append-only autoresearch/results.jsonl."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "autoresearch" / "results.jsonl"
TRACE_PATH = ROOT / "inspector" / "public" / "trace.json"

STAGES_META = [
    {"stage": 1, "name": "Fast Screen", "input_bytes": 32768, "budget_s": 10},
    {"stage": 2, "name": "Mid Validation", "input_bytes": 262144, "budget_s": 25},
    {"stage": 3, "name": "Full Scale", "input_bytes": 1048576, "budget_s": 60},
]


def load_experiments(results_path: Path = RESULTS_PATH) -> list[dict]:
    if not results_path.exists():
        return []
    exps: list[dict] = []
    for line in results_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        exps.append(json.loads(line))
    return exps


def append_experiment(entry: dict, results_path: Path = RESULTS_PATH) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, separators=(",", ":")) + "\n")


def build_trace(
    run_tag: str = "nov28-run1",
    results_path: Path = RESULTS_PATH,
    trace_path: Path = TRACE_PATH,
) -> dict:
    experiments = load_experiments(results_path)

    current_stage = 1
    no_improve_streak = 0
    best_exp_id = None
    best_commit = None
    best_bpb = None

    for exp in experiments:
        st = int(exp.get("stage", 1))
        status = exp.get("status", "")
        if status == "baseline":
            current_stage = st
            no_improve_streak = 0
            best_exp_id = exp.get("exp_id")
            best_commit = exp.get("commit")
            best_bpb = exp.get("mean_bpb")
        elif status == "keep":
            current_stage = st
            no_improve_streak = 0
            best_exp_id = exp.get("exp_id")
            best_commit = exp.get("commit")
            best_bpb = exp.get("mean_bpb")
        elif status in ("discard", "crash"):
            if st == current_stage:
                no_improve_streak += 1

    trace = {
        "run_tag": run_tag,
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "current_stage": current_stage,
        "no_improve_streak": no_improve_streak,
        "best_exp_id": best_exp_id,
        "best_commit": best_commit,
        "best_bpb": best_bpb,
        "stages": STAGES_META,
        "experiments": experiments,
    }

    trace_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = trace_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(trace_path)
    return trace


def main() -> None:
    parser = argparse.ArgumentParser(description="Append experiment and rebuild trace.json.")
    parser.add_argument("--run-tag", type=str, default="nov28-run1")
    parser.add_argument("--append", type=str, default=None, help="Path to JSON file for one experiment entry.")
    args = parser.parse_args()

    if args.append:
        entry = json.loads(Path(args.append).read_text(encoding="utf-8"))
        append_experiment(entry)

    trace = build_trace(run_tag=args.run_tag)
    print(
        f"Updated {TRACE_PATH} ({len(trace['experiments'])} experiments, "
        f"stage={trace['current_stage']}, best_bpb={trace['best_bpb']}, "
        f"streak={trace['no_improve_streak']})"
    )


if __name__ == "__main__":
    main()
