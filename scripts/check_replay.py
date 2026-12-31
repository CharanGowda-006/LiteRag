"""Compare deterministic retrieval decisions from two evaluation runs."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("objective", "precision", "recall", "f1", "precision_at_k", "recall_at_k",
           "mrr_at_k", "ndcg_at_k", "expansions", "retrieved_tokens", "edges_examined",
           "initial_sufficient", "recovered_any", "recovered_all", "cumulative_reward")


def read_traces(directory):
    result = {}
    with (directory / "traces.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["method"], row["question_id"])
            if key in result:
                raise ValueError(f"Duplicate trace: {key}")
            result[key] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=ROOT / "results/evaluation/stage9/holdout/base-full")
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results/reports/stage10/holdout-replay.json")
    args = parser.parse_args()
    reference, replay = read_traces(args.reference), read_traces(args.replay)
    if set(reference) != set(replay):
        raise ValueError("Methods or question IDs differ")
    for key, old in reference.items():
        new = replay[key]
        for field in ("initial_ids", "evidence_ids", "actions", "context", "termination_reason"):
            if old[field] != new[field]:
                raise ValueError(f"{field} differs for {key}")
        for metric in METRICS:
            a, b = old["metrics"].get(metric), new["metrics"].get(metric)
            if (a is None) != (b is None) or (a is not None and abs(a - b) > 1e-9):
                raise ValueError(f"{metric} differs for {key}")
    result = {"status": "passed", "matched_traces": len(reference),
              "methods": len({key[0] for key in reference}),
              "questions": len({key[1] for key in reference}),
              "comparison": "retrieval actions, evidence, context, termination and deterministic metrics",
              "excluded": "generation and timing measurements"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Replay verification passed: {args.output}")


if __name__ == "__main__":
    main()
