"""Bounded, gold-free features for the graph retrieval policy."""
from itertools import combinations

import numpy as np

from src.graph.construction import enode, pnode
from src.retrieval.baselines import context_confidence, token_count


DEFAULT_FEATURES = (
    "mean_anchor_similarity", "max_anchor_similarity", "anchor_similarity_variance",
    "max_frontier_similarity", "mean_frontier_similarity", "frontier_size",
    "local_graph_density", "community_overlap", "query_entity_overlap",
    "context_size", "expansion_depth", "expansion_count", "retrieval_confidence",
    "remaining_budget",
)
OPTIONAL_FEATURES = ("max_frontier_score", "mean_frontier_score", "context_fraction")


def unit(value):
    return float(np.clip(value, 0.0, 1.0))


def feature_names(config):
    names = tuple(config.get("state_features", DEFAULT_FEATURES))
    unknown = set(names) - set(DEFAULT_FEATURES + OPTIONAL_FEATURES)
    if not names or unknown or len(set(names)) != len(names):
        raise ValueError(f"Invalid state features: {names}; unknown: {sorted(unknown)}")
    return names


def build_state(row, graph, anchors, evidence, semantic, frontier, expansions, budget,
                depth, max_depth, config, query_vector=None):
    names = feature_names(config)
    anchor_sims = [unit(semantic[p]) for p in anchors]
    frontier_sims = [unit(semantic[p]) for p in frontier.items]
    frontier_scores = [unit(item.score) for item in frontier.items.values()]
    paragraph_map = {p["id"]: p for p in row["paragraphs"]}
    evidence_entities = {e for pid in evidence for e in graph.nodes[pnode(pid)]["entities"]}
    query_entities = set(graph.graph["query_entities"].get(row["id"], []))
    evidence_communities = {c for pid in evidence for c in graph.nodes[pnode(pid)]["communities"]}
    query_communities = {graph.nodes[enode(e)]["community"] for e in query_entities if enode(e) in graph}
    local_nodes = {pnode(p) for p in evidence} | {enode(e) for e in evidence_entities}
    possible = len(local_nodes) * (len(local_nodes) - 1) / 2
    density = sum(graph.has_edge(a, b) for a, b in combinations(local_nodes, 2)) / possible if possible else 0
    tokens = sum(token_count(paragraph_map[p]["title"] + " " + paragraph_map[p]["text"])
                 for p in evidence)
    confidence = context_confidence(row, evidence, semantic, {
        "confidence_top_m": config["confidence_top_m"],
        "semantic_weight": config["confidence_semantic_weight"]})
    scale = float(config["context_token_scale"])
    if scale <= 0:
        raise ValueError("context_token_scale must be positive")
    values = {
        "mean_anchor_similarity": np.mean(anchor_sims) if anchor_sims else 0,
        "max_anchor_similarity": max(anchor_sims, default=0),
        "anchor_similarity_variance": 4 * np.var(anchor_sims) if anchor_sims else 0,
        "max_frontier_similarity": max(frontier_sims, default=0),
        "mean_frontier_similarity": np.mean(frontier_sims) if frontier_sims else 0,
        "frontier_size": len(frontier.items) / max(1, len(paragraph_map)),
        "local_graph_density": density,
        "community_overlap": len(query_communities & evidence_communities) / max(1, len(query_communities)),
        "query_entity_overlap": len(query_entities & evidence_entities) / max(1, len(query_entities)),
        "context_size": tokens / scale,
        "expansion_depth": depth / max(1, max_depth),
        "expansion_count": expansions / max(1, budget),
        "retrieval_confidence": confidence,
        "remaining_budget": max(0, budget - expansions) / max(1, budget),
        "max_frontier_score": max(frontier_scores, default=0),
        "mean_frontier_score": np.mean(frontier_scores) if frontier_scores else 0,
        "context_fraction": len(evidence) / max(1, len(paragraph_map)),
    }
    vector = [unit(values[name]) for name in names]
    dims = int(config.get("query_embedding_dimensions", 0))
    if dims < 0 or (dims and (query_vector is None or dims > len(query_vector))):
        raise ValueError("Invalid query embedding dimensions")
    if dims:
        vector.extend(unit((float(x) + 1) / 2) for x in query_vector[:dims])
    return np.asarray(vector, dtype=np.float32)
