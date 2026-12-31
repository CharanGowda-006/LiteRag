"""Non-RL retrieval policies. This module never accepts annotations."""
import hashlib
import random
import re
from time import perf_counter

from src.graph.expansion import GraphFrontier
from .anchors import score_candidates
from .lexical import tokenize

MODES = ("dense_only", "never_expand", "always_expand", "heuristic_adaptive")
OPTIONAL_MODES = ("random",)
STOP_WORDS = set("the a an and or of to in on at for by with is was were are be been "
                 "who what which when where how did does do from that this it as".split())


def token_count(text):
    """Provider-independent token estimate, including punctuation."""
    return len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))


def context_confidence(row, evidence, semantic, config):
    if not evidence:
        return 0.0
    m = max(1, int(config["confidence_top_m"]))
    sims = sorted((max(0.0, min(1.0, float(semantic[p]))) for p in evidence), reverse=True)
    # Average the strongest semantic matches and the covered query terms.
    mean_sem = sum(sims[:m]) / len(sims[:m])
    query = {t for t in tokenize(row["question"]) if t not in STOP_WORDS}
    paragraphs = {p["id"]: p for p in row["paragraphs"]}
    words = {t for pid in evidence for t in tokenize(
        paragraphs[pid]["title"] + " " + paragraphs[pid]["text"])}
    coverage = len(query & words) / len(query) if query else 0.0
    weight = float(config["semantic_weight"])
    if not 0 <= weight <= 1:
        raise ValueError("semantic_weight must be in [0, 1]")
    return weight * mean_sem + (1 - weight) * coverage


def retrieve(row, embeddings, graph, retrieval, graph_config, settings, mode):
    """Return ranked evidence and an inference-only decision trace."""
    if mode not in MODES + OPTIONAL_MODES:
        raise ValueError(f"Unknown retrieval mode: {mode}")
    budget = int(settings["max_expansions"])
    k = int(retrieval["top_k"])
    if budget < 0 or k < 1:
        raise ValueError("Expected positive top_k and nonnegative expansion budget")
    start = perf_counter()
    paragraphs = {p["id"]: p for p in row["paragraphs"]}
    ids = list(paragraphs)
    if mode == "dense_only":
        scores = embeddings.scores(row["id"], ids)
        ranked = sorted(({"paragraph_id": pid, "semantic": float(score)}
                         for pid, score in zip(ids, scores)),
                        key=lambda r: (-r["semantic"], r["paragraph_id"]))
    else:
        ranked = score_candidates(row, embeddings, graph, retrieval, graph_config)
    semantic = {r["paragraph_id"]: r["semantic"] for r in ranked}
    anchors = ranked[:k]
    evidence = [r["paragraph_id"] for r in anchors]
    initial = list(evidence)
    actions = []
    frontier = None
    if mode in ("always_expand", "heuristic_adaptive", "random"):
        frontier = GraphFrontier(graph, ids, evidence, semantic, graph_config,
                                 max((semantic[p] for p in evidence), default=0.0))
    rng = random.Random(int.from_bytes(hashlib.sha256(
        f"{settings['seed']}:{row['id']}".encode()).digest()[:8], "big"))
    expansions = 0
    while True:
        item = frontier.peek() if frontier else None
        confidence = None
        reason = None
        if mode in ("dense_only", "never_expand"):
            reason = "fixed_stop"
        elif expansions >= budget:
            reason = "budget"
        elif item is None:
            reason = "empty_frontier"
        elif mode == "heuristic_adaptive":
            heuristic = settings["heuristic"]
            confidence = context_confidence(row, evidence, semantic, heuristic)
            if confidence >= heuristic["sufficient_confidence"]:
                reason = "sufficient_context"
            elif item.score < heuristic["min_frontier_score"]:
                reason = "low_frontier_score"
        elif mode == "random":
            probability = float(settings["random_expand_probability"])
            if not 0 <= probability <= 1:
                raise ValueError("random_expand_probability must be in [0, 1]")
            if rng.random() >= probability:
                reason = "random_stop"
        if reason:
            actions.append({"action": "STOP", "reason": reason, "confidence": confidence})
            break
        before = set(frontier.items)
        edges_before = frontier.edges_examined
        item = frontier.expand()
        evidence.append(item.paragraph_id)
        expansions += 1
        actions.append({"action": "EXPAND", "paragraph_id": item.paragraph_id,
                        "parent": item.parent, "depth": item.depth, "score": item.score,
                        "confidence": confidence,
                        "new_frontier": sorted(set(frontier.items) - before),
                        "edges_examined": frontier.edges_examined - edges_before,
                        "new_tokens": token_count(paragraphs[item.paragraph_id]["title"] + " " +
                                                  paragraphs[item.paragraph_id]["text"])})
    elapsed = perf_counter() - start
    tokens = sum(token_count(paragraphs[p]["title"] + " " + paragraphs[p]["text"])
                 for p in evidence)
    return {"question_id": row["id"], "mode": mode, "anchors": anchors,
            "initial_ids": initial, "actions": actions, "evidence_ids": evidence,
            "original_indices": {p: paragraphs[p]["original_indices"] for p in evidence},
            "expansions": expansions, "retrieved_tokens": tokens,
            "retrieval_seconds": elapsed,
            "graph_seconds": frontier.traversal_seconds if frontier else 0.0,
            "edges_examined": frontier.edges_examined if frontier else 0}
