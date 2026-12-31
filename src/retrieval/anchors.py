"""Independent hybrid anchor selection with inspectable component scores."""
import numpy as np

from .community import community_scores
from .lexical import bm25_scores


def minmax(values):
    a = np.asarray(values, dtype=np.float64)
    if not a.size or np.max(a) - np.min(a) < 1e-12:
        return np.zeros_like(a)
    return (a - np.min(a)) / (np.max(a) - np.min(a))


def score_candidates(row, embeddings, graph, config, graph_config):
    paragraphs = row["paragraphs"]
    ids = [p["id"] for p in paragraphs]
    sem = embeddings.scores(row["id"], ids)
    lex = bm25_scores(row["question"], paragraphs, **config["bm25"])
    com = community_scores(graph, row["id"], ids, graph_config["hub_degree"])
    weights = config["weights"]
    w = np.array([weights["semantic"], weights["lexical"], weights["community"]], dtype=float)
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("Retrieval weights must be nonnegative with positive sum")
    w /= w.sum()
    normalized = np.stack([minmax(sem), minmax(lex), minmax(com)], axis=1)
    combined = normalized @ w
    records = []
    for i, pid in enumerate(ids):
        from src.graph.construction import pnode
        records.append({"paragraph_id": pid, "semantic": float(sem[i]),
                        "lexical": float(lex[i]), "community": float(com[i]),
                        "normalized": normalized[i].tolist(), "combined": float(combined[i]),
                        "entities": graph.nodes[pnode(pid)]["entities"]})
    return sorted(records, key=lambda r: (-r["combined"], r["paragraph_id"]))


def select_anchors(row, embeddings, graph, config, graph_config):
    return score_candidates(row, embeddings, graph, config, graph_config)[:config["top_k"]]
