"""Independently check saved evidence metrics with scikit-learn and pandas."""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", type=Path, default=ROOT / "results/evaluation/stage9/holdout/base-full")
    parser.add_argument("--output", type=Path, default=ROOT / "results/reports/stage10/metric-audit.json")
    args = parser.parse_args()
    rows = []
    with (args.evaluation_dir / "traces.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            trace = json.loads(line)
            gold, retrieved = set(trace["supporting_ids"] or []), set(trace["evidence_ids"])
            if not gold:
                raise ValueError("The metric audit requires labeled traces")
            universe = sorted(gold | retrieved)
            p, r, f, _ = precision_recall_fscore_support(
                [int(pid in gold) for pid in universe], [int(pid in retrieved) for pid in universe],
                average="binary", zero_division=0)
            for key, value in (("precision", p), ("recall", r), ("f1", f)):
                if abs(trace["metrics"][key] - value) > 1e-9:
                    raise ValueError(f"{key} mismatch for {trace['method']}/{trace['question_id']}")
            rows.append({"method": trace["method"], "precision": p, "recall": r, "f1": f})
    frame = pd.DataFrame(rows)
    summary = json.loads((args.evaluation_dir / "summary.json").read_text(encoding="utf-8"))
    saved = {r["method"]: r for r in summary if r["hop_count"] == "all"}
    grouped = frame.groupby("method", sort=True)[["precision", "recall", "f1"]].mean()
    for method, metrics in grouped.iterrows():
        for key, value in metrics.items():
            if abs(saved[method][key] - value) > 1e-9:
                raise ValueError(f"Aggregate {key} mismatch for {method}")
    result = {"status": "passed", "traces": len(frame), "methods": len(grouped),
              "method_means": grouped.to_dict(orient="index")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Metric audit passed: {args.output}")


if __name__ == "__main__":
    main()
