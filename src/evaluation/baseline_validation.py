"""Stage 3 baseline validation and per-question traces."""
import csv
import json
import math
from pathlib import Path
from time import time

from src.data.dataset import iter_jsonl
from src.data.download import sha256
from src.retrieval.baselines import MODES, retrieve


def evidence_metrics(result, gold, k, row, answers):
    ids = result["evidence_ids"]
    top = ids[:k]
    hits = sum(p in gold for p in top)
    precision = hits / k
    recall = hits / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    all_hits = len(set(ids) & gold)
    set_f1 = 2 * all_hits / (len(ids) + len(gold)) if ids or gold else 0.0
    mrr = next((1.0 / rank for rank, p in enumerate(top, 1) if p in gold), 0.0)
    dcg = sum(1 / math.log2(i + 2) for i, p in enumerate(top) if p in gold)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(gold))))
    paragraphs = {p["id"]: p for p in row["paragraphs"]}
    context = " ".join(paragraphs[p]["title"] + " " + paragraphs[p]["text"] for p in ids).casefold()
    answer_present = any(a.strip().casefold() in context for a in answers if isinstance(a, str) and a.strip())
    initial = set(result["initial_ids"])
    return {"precision_at_k": precision, "recall_at_k": recall, "f1_at_k": f1,
            "retrieved_f1": set_f1, "retrieved_recall": all_hits / len(gold) if gold else 0.0,
            "mrr_at_k": mrr, "ndcg_at_k": dcg / ideal if ideal else 0.0,
            "answer_in_context": float(answer_present),
            "initial_sufficient": float(gold <= initial),
            "recovered_missing": float(bool(gold - initial) and gold <= set(ids))}


def validate(samples, split, embeddings, graph, retrieval, graph_config, settings,
             output, modes=MODES, limit=None):
    root, out = Path(samples), Path(output)
    source = root / f"{split}.inputs.jsonl"
    label_path = root / f"{split}.labels.jsonl"
    labels = {r["id"]: r for r in iter_jsonl(label_path)} if label_path.exists() else {}
    out.mkdir(parents=True, exist_ok=True)
    accum = {mode: [] for mode in modes}
    with (out / "traces.jsonl").open("w", encoding="utf-8") as traces:
        for i, row in enumerate(iter_jsonl(source)):
            if limit is not None and i >= limit:
                break
            label = labels.get(row["id"])
            for mode in modes:
                result = retrieve(row, embeddings, graph, retrieval, graph_config, settings, mode)
                metrics = None
                if label and label.get("has_gold"):
                    answers = [label.get("answer")] + (label.get("answer_aliases") or [])
                    metrics = evidence_metrics(result, set(label["supporting_ids"]),
                                               retrieval["top_k"], row, answers)
                result["metrics"] = metrics
                traces.write(json.dumps(result, ensure_ascii=False) + "\n")
                stats = {key: result[key] for key in ("expansions", "retrieved_tokens",
                         "retrieval_seconds", "graph_seconds", "edges_examined")}
                stats["retrieved_paragraphs"] = len(result["evidence_ids"])
                stats.update(metrics or {})
                accum[mode].append(stats)
    summary = []
    for mode, rows in accum.items():
        keys = sorted({key for row in rows for key in row})
        entry = {"mode": mode, "questions": len(rows)}
        for key in keys:
            values = [r[key] for r in rows if key in r]
            entry[key] = sum(values) / len(values)
        summary.append(entry)
    fields = ["mode", "questions"] + sorted({k for row in summary for k in row} - {"mode", "questions"})
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    manifest = {"schema_version": 1, "created_unix": time(), "split": split,
                "source_sha256": sha256(source), "labels_sha256": sha256(label_path) if label_path.exists() else None,
                "modes": list(modes), "limit": limit, "retrieval": retrieval,
                "graph": graph_config, "baselines": settings,
                "metric_note": "P/R/F1@K use initial ranked evidence prefix; retrieved_f1 uses all retrieved paragraphs. "
                               "Timing excludes offline embedding and graph construction."}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"output": str(out), "summary": summary}


def tune_heuristic(samples, embeddings, graph, retrieval, graph_config, settings):
    """Select a heuristic on dev only, without changing the checked-in settings."""
    root = Path(samples)
    labels = {r["id"]: r for r in iter_jsonl(root / "dev.labels.jsonl")}
    rows = list(iter_jsonl(root / "dev.inputs.jsonl"))
    if not rows or any(not labels[r["id"]].get("has_gold") for r in rows):
        raise ValueError("Heuristic tuning requires labeled development data")
    results = []
    for frontier in settings["heuristic"]["frontier_grid"]:
        for confidence in settings["heuristic"]["confidence_grid"]:
            heuristic = dict(settings["heuristic"], min_frontier_score=frontier,
                             sufficient_confidence=confidence)
            config = dict(settings, heuristic=heuristic)
            qualities, costs = [], []
            for row in rows:
                result = retrieve(row, embeddings, graph, retrieval, graph_config, config, "heuristic_adaptive")
                gold = set(labels[row["id"]]["supporting_ids"])
                found = set(result["evidence_ids"])
                qualities.append(2 * len(found & gold) / max(1, len(found) + len(gold)))
                costs.append(result["expansions"])
            f1, expansions = sum(qualities) / len(rows), sum(costs) / len(rows)
            results.append({"min_frontier_score": frontier, "sufficient_confidence": confidence,
                            "mean_f1": f1, "mean_expansions": expansions,
                            "objective": f1 - settings["heuristic"]["expansion_cost"] * expansions})
    return {"split": "dev", "questions": len(rows), "grid": results,
            "recommendation": max(results, key=lambda r: r["objective"])}
