"""Aggregate and visualize diagnostic records without changing retrieval."""
import csv
import json
from pathlib import Path
from time import time

from src.data.dataset import iter_jsonl
from src.data.download import sha256
from .diagnostics import analyze_question


def summarize(rows):
    metrics = [row["metrics"] if "metrics" in row else
               {k: v for k, v in row.items() if k not in ("question_id", "anchor_mode", "hop_count")}
               for row in rows]
    keys = list(metrics[0]) if metrics else []
    totals = {key: sum(row[key] for row in metrics) for key in keys}
    n = len(rows)
    def ratio(a, b):
        return a / b if b else 0.0
    missing = totals.get("missing_count", 0)
    result = {"questions": n}
    result.update({key: ratio(value, n) for key, value in totals.items()})
    result.update({
        "missing_support_total": missing,
        "raw_reachable_fraction": ratio(totals.get("raw_reachable_missing", 0), missing),
        "hub_reachable_fraction": ratio(totals.get("hub_reachable_missing", 0), missing),
        "semantic_reachable_fraction": ratio(totals.get("semantic_reachable_missing", 0), missing),
        "depth_reachable_fraction": ratio(totals.get("depth_reachable_missing", 0), missing),
        "actual_recovered_fraction": ratio(totals.get("actual_recovered", 0), missing),
        "expansion_precision_micro": ratio(totals.get("actual_recovered", 0),
                                           totals.get("actual_expansions", 0)),
        "conditional_full_recovery": ratio(totals.get("recovered_all_missing", 0),
                                            sum(r["missing_count"] > 0 for r in metrics)),
    })
    return result


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(summary, out):
    import os
    import tempfile
    cache = tempfile.TemporaryDirectory(prefix="graph-rl-mpl-")
    previous_cache = os.environ.get("MPLCONFIGDIR")
    if previous_cache is None:
        os.environ["MPLCONFIGDIR"] = cache.name
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    all_rows = [r for r in summary if r["hop"] == "all"]
    labels = ["Raw graph", "Hub filter", "Semantic filter", "Depth limit", "Greedy"]
    keys = ["raw_reachable_fraction", "hub_reachable_fraction", "semantic_reachable_fraction",
            "depth_reachable_fraction", "actual_recovered_fraction"]
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for row in all_rows:
        ax.plot(labels, [row[k] for k in keys], marker="o", label=row["anchor_mode"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Fraction of initially missing support")
    ax.set_title("Evidence reachability and actual recovery")
    ax.grid(axis="y", alpha=.25)
    ax.legend()
    fig.savefig(Path(out) / "reachability.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    x = list(range(len(all_rows)))
    ax.bar([i - .18 for i in x], [r["initial_f1"] for r in all_rows], .36, label="Initial")
    ax.bar([i + .18 for i in x], [r["final_f1"] for r in all_rows], .36, label="After expansion")
    ax.set_xticks(x, [r["anchor_mode"] for r in all_rows])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean evidence F1")
    ax.set_title("Evidence quality before and after expansion")
    ax.legend()
    fig.savefig(Path(out) / "quality.png", dpi=150)
    plt.close(fig)
    if previous_cache is None:
        os.environ.pop("MPLCONFIGDIR", None)
    cache.cleanup()


def run_diagnostics(samples, split, embeddings, graph, retrieval, graph_config,
                    budget, output, modes=("hybrid", "dense"), limit=None, state_limit=20000):
    if split not in ("train", "dev"):
        raise ValueError("Gold-aware diagnostics are restricted to train or dev")
    if budget < 0 or state_limit < 1 or retrieval["top_k"] < 1 or graph_config["max_depth"] < 0:
        raise ValueError("Invalid diagnostic budget, depth, K or state limit")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    root, out = Path(samples), Path(output)
    source = root / f"{split}.inputs.jsonl"
    label_path = root / f"{split}.labels.jsonl"
    labels = {r["id"]: r for r in iter_jsonl(label_path)}
    out.mkdir(parents=True, exist_ok=True)
    records = []
    with (out / "details.jsonl").open("w", encoding="utf-8") as detail:
        for i, row in enumerate(iter_jsonl(source)):
            if limit is not None and i >= limit:
                break
            label = labels.get(row["id"])
            if not label or not label.get("has_gold"):
                raise ValueError(f"Missing gold annotations: {row['id']}")
            for mode in modes:
                result = analyze_question(row, graph, embeddings, retrieval, graph_config,
                                          label["supporting_ids"], mode, budget, state_limit)
                result["hop_count"] = label["hop_count"]
                detail.write(json.dumps(result, ensure_ascii=False) + "\n")
                records.append({"question_id": row["id"], "anchor_mode": mode,
                                "hop_count": label["hop_count"], **result["metrics"]})
    if not records:
        raise ValueError("No questions to diagnose")
    write_csv(out / "questions.csv", records)
    summary = []
    for mode in modes:
        group = [r for r in records if r["anchor_mode"] == mode]
        for hop in ["all"] + sorted({r["hop_count"] for r in group}):
            subset = group if hop == "all" else [r for r in group if r["hop_count"] == hop]
            summary.append({"anchor_mode": mode, "hop": hop, **summarize(subset)})
    write_csv(out / "summary.csv", summary)
    manifest = {"schema_version": 1, "created_unix": time(), "split": split,
                "source_sha256": sha256(source), "labels_sha256": sha256(label_path),
                "retrieval": retrieval, "graph": graph_config, "budget": budget,
                "modes": list(modes), "limit": limit, "oracle_state_limit": state_limit,
                "notes": [
                    "Reachability uses candidate-restricted paragraph paths.",
                    "Fractions use initially missing supporting paragraphs as denominator.",
                    "The bounded oracle permits shortest paths through selected paragraphs and is a planning upper bound.",
                    "Oracle exact=0 indicates the search was truncated before proving optimality.",
                    "RL training and reward diagnostics require later-stage artifacts."]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    plot_summary(summary, out)
    return {"output": str(out), "summary": [r for r in summary if r["hop"] == "all"]}
