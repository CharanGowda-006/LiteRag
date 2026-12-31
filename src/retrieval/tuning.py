"""Validation-only tuning of anchor weights and adaptive thresholds."""
import json
from pathlib import Path

import numpy as np

from src.data.dataset import iter_jsonl
from src.graph.expansion import GraphFrontier
from .anchors import minmax
from .community import community_scores
from .lexical import bm25_scores


def f1(ids, gold):
    found = set(ids)
    return 2 * len(found & gold) / max(1, len(found) + len(gold))


def tune(samples_dir, embeddings, graph, retrieval, graph_config, budget=4, cost=0.02):
    """Use dev labels for tuning only. Return recommendations without changing configs."""
    root = Path(samples_dir)
    labels = {r["id"]: r for r in iter_jsonl(root / "dev.labels.jsonl")}
    rows = list(iter_jsonl(root / "dev.inputs.jsonl"))
    if not rows or any(not labels[r["id"]]["has_gold"] for r in rows):
        raise ValueError("Tuning requires labeled development examples")
    features = []
    for row in rows:
        ids = [p["id"] for p in row["paragraphs"]]
        sem = embeddings.scores(row["id"], ids)
        lex = bm25_scores(row["question"], row["paragraphs"], **retrieval["bm25"])
        com = community_scores(graph, row["id"], ids, graph_config["hub_degree"])
        features.append((row["id"], ids, sem, np.stack([minmax(sem), minmax(lex), minmax(com)], axis=1),
                         set(labels[row["id"]]["supporting_ids"])))
    weights_results = []
    for weights in retrieval["weight_grid"]:
        w = np.asarray(weights, dtype=float)
        if np.any(w < 0) or not w.sum():
            raise ValueError("Invalid weight grid")
        values = []
        for _, ids, _, matrix, gold in features:
            scores = matrix @ (w / w.sum())
            ranked = sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))
            values.append(f1([ids[i] for i in ranked[:retrieval["top_k"]]], gold))
        weights_results.append({"weights": weights, "mean_anchor_f1": float(np.mean(values))})
    best = max(weights_results, key=lambda x: x["mean_anchor_f1"])["weights"]
    threshold_results = []
    for low, high in graph_config["threshold_grid"]:
        settings = dict(graph_config, threshold_low=low, threshold_high=high)
        values, expansions = [], []
        for _, ids, sem, matrix, gold in features:
            scores = matrix @ (np.array(best) / sum(best))
            ranked = sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))
            anchors = [ids[i] for i in ranked[:retrieval["top_k"]]]
            confidence = max((float(sem[i]) for i in ranked[:retrieval["top_k"]]), default=0)
            frontier = GraphFrontier(graph, ids, anchors, dict(zip(ids, sem)), settings, confidence)
            count = 0
            while count < budget and frontier.expand() is not None:
                count += 1
            values.append(f1(frontier.visited, gold))
            expansions.append(count)
        quality, operations = float(np.mean(values)), float(np.mean(expansions))
        threshold_results.append({"low": low, "high": high, "mean_f1": quality,
                                  "mean_expansions": operations, "objective": quality - cost * operations})
    return {"split": "dev", "questions": len(rows), "budget": budget, "expansion_cost": cost,
            "weight_results": weights_results, "recommended_weights": best,
            "threshold_results": threshold_results,
            "recommended_threshold": max(threshold_results, key=lambda x: x["objective"])}
