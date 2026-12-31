"""Dev-only counterfactuals for semantic threshold and hub filtering."""
import json
from pathlib import Path
from time import time

from src.data.dataset import iter_jsonl
from src.data.download import sha256
from src.graph.expansion import GraphFrontier
from src.retrieval.anchors import score_candidates
from .diagnostic_reports import write_csv


def run_sweep(samples, embeddings, graph, retrieval, graph_config, sweep_config, budget, output):
    if budget < 0:
        raise ValueError("Budget must be nonnegative")
    root, out = Path(samples), Path(output)
    source, label_path = root / "dev.inputs.jsonl", root / "dev.labels.jsonl"
    labels = {r["id"]: r for r in iter_jsonl(label_path)}
    variants = []
    for low, high in sweep_config["threshold_pairs"]:
        variants.append({"variant": f"threshold_{low:.2f}_{high:.2f}",
                         "threshold_low": low, "threshold_high": high,
                         "hub_degree": graph_config["hub_degree"]})
    sensitivity = sweep_config["hub_sensitivity"]
    low, high = sensitivity["threshold_pair"]
    for degree in sensitivity["degrees"]:
        variants.append({"variant": f"hub_{degree}_at_{low:.2f}_{high:.2f}",
                         "threshold_low": low, "threshold_high": high, "hub_degree": degree})
    totals = {v["variant"]: {"n": 0, "f1": 0., "recall": 0., "precision": 0.,
                             "expansions": 0., "recovered": 0., "irrelevant": 0.,
                             "full_recovery": 0., "edges_examined": 0.} for v in variants}
    baseline = {"n": 0, "f1": 0., "recall": 0., "precision": 0., "expansions": 0.,
                "recovered": 0., "irrelevant": 0., "full_recovery": 0., "edges_examined": 0.}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "questions.jsonl").open("w", encoding="utf-8") as stream:
        for row in iter_jsonl(source):
            label = labels.get(row["id"])
            if not label or not label.get("has_gold"):
                raise ValueError("Sweep requires labeled development data")
            gold = set(label["supporting_ids"])
            ranked = score_candidates(row, embeddings, graph, retrieval, graph_config)
            ids = [p["paragraph_id"] for p in ranked]
            semantic = {p["paragraph_id"]: p["semantic"] for p in ranked}
            anchors = ids[:retrieval["top_k"]]
            initial = set(anchors)
            hits = len(initial & gold)
            baseline["n"] += 1
            baseline["f1"] += 2 * hits / max(1, len(initial) + len(gold))
            baseline["recall"] += hits / max(1, len(gold))
            baseline["precision"] += hits / max(1, len(initial))
            confidence = max((semantic[p] for p in anchors), default=0)
            for variant in variants:
                config = dict(graph_config, **{k: v for k, v in variant.items() if k != "variant"})
                frontier = GraphFrontier(graph, ids, anchors, semantic, config, confidence)
                for _ in range(budget):
                    if frontier.expand() is None:
                        break
                found = frontier.visited
                added = found - initial
                hits = len(found & gold)
                metrics = {"f1": 2 * hits / max(1, len(found) + len(gold)),
                           "recall": hits / max(1, len(gold)),
                           "precision": hits / max(1, len(found)),
                           "expansions": len(added), "recovered": len(added & gold),
                           "irrelevant": len(added - gold),
                           "full_recovery": int(bool(gold - initial) and gold <= found),
                           "edges_examined": frontier.edges_examined}
                stream.write(json.dumps({"question_id": row["id"], "variant": variant["variant"],
                                         **metrics}) + "\n")
                acc = totals[variant["variant"]]
                acc["n"] += 1
                for key, value in metrics.items():
                    acc[key] += value
    summary = []
    cost = float(sweep_config["expansion_cost"])
    if cost < 0:
        raise ValueError("Expansion cost must be nonnegative")
    for variant in variants:
        acc = totals[variant["variant"]]
        n = acc["n"]
        if not n:
            raise ValueError("Empty development sample")
        means = {k: v / n for k, v in acc.items() if k != "n"}
        summary.append({**variant, "questions": n, **means,
                        "objective": means["f1"] - cost * means["expansions"]})
    n = baseline["n"]
    means = {k: v / n for k, v in baseline.items() if k != "n"}
    summary.append({"variant": "no_expand", "threshold_low": None, "threshold_high": None,
                    "hub_degree": graph_config["hub_degree"], "questions": n, **means,
                    "objective": means["f1"]})
    write_csv(out / "summary.csv", summary)
    manifest = {"split": "dev", "created_unix": time(), "source_sha256": sha256(source),
                "labels_sha256": sha256(label_path), "budget": budget, "retrieval": retrieval,
                "graph": graph_config, "sweep": sweep_config,
                "note": "All variants use hybrid anchors and greedy expansion. No settings are applied."}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    plot_sweep(summary, out)
    best_quality = max(summary[:-1], key=lambda r: r["f1"])
    best_objective = max(summary, key=lambda r: r["objective"])
    (out / "report.md").write_text(
        "# Development sensitivity sweep\n\n"
        f"Questions: {n}. Expansion cost: {cost:.3f} F1 units per operation.\n\n"
        f"Highest F1 among expanding variants: **{best_quality['variant']}** "
        f"(F1 {best_quality['f1']:.4f}, recall {best_quality['recall']:.4f}, "
        f"mean expansions {best_quality['expansions']:.3f}).\n\n"
        f"Highest cost-adjusted objective, including no expansion: **{best_objective['variant']}** "
        f"(objective {best_objective['objective']:.4f}).\n\n"
        "These are development-only comparisons. No configuration was changed.\n",
        encoding="utf-8")
    return {"output": str(out), "summary": summary}


def plot_sweep(summary, out):
    import os
    import tempfile
    with tempfile.TemporaryDirectory(prefix="graph-rl-mpl-") as cache:
        previous = os.environ.get("MPLCONFIGDIR")
        if previous is None:
            os.environ["MPLCONFIGDIR"] = cache
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            rows = [r for r in summary if r["variant"].startswith("threshold_")]
            fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
            x = [r["expansions"] for r in rows]
            y = [r["f1"] for r in rows]
            ax.plot(x, y, marker="o")
            for a, b, row in zip(x, y, rows):
                ax.annotate(f'{row["threshold_low"]:.2f}/{row["threshold_high"]:.2f}',
                            (a, b), xytext=(4, 5), textcoords="offset points", fontsize=8)
            ax.set_xlabel("Mean expansions per question")
            ax.set_ylabel("Mean evidence F1")
            ax.set_title("Semantic threshold sensitivity on dev")
            ax.grid(alpha=.25)
            fig.savefig(Path(out) / "threshold_tradeoff.png", dpi=150)
            plt.close(fig)
        finally:
            if previous is None:
                os.environ.pop("MPLCONFIGDIR", None)
