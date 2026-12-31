"""Gold-aware offline diagnostics. Nothing in this module is used by a policy."""
from collections import deque
from pathlib import Path
import csv
import json
import math

from src.data.dataset import iter_jsonl
from src.data.download import sha256
from src.graph.construction import enode, pnode
from src.graph.expansion import GraphFrontier, dynamic_threshold
from src.retrieval.anchors import score_candidates


def candidate_adjacency(graph, ids, hub_degree):
    """Mirror the frontier's paragraph and shared-entity paths inside one question."""
    raw = {p: set() for p in ids}
    filtered = {p: set() for p in ids}
    entities = {p: set(graph.nodes[pnode(p)]["entities"]) for p in ids}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            direct = graph.has_edge(pnode(a), pnode(b))
            shared = entities[a] & entities[b]
            if direct or shared:
                raw[a].add(b)
                raw[b].add(a)
            usable = direct or any(graph.nodes[enode(e)].get("paragraph_degree", 1) <= hub_degree
                                   for e in shared)
            if usable:
                filtered[a].add(b)
                filtered[b].add(a)
    return raw, filtered


def distances(adjacency, anchors, allowed=None, max_depth=None):
    """Shortest paragraph-hop distances, optionally restricting entry to allowed nodes."""
    distance = dict.fromkeys(anchors, 0)
    queue = deque(anchors)
    while queue:
        node = queue.popleft()
        depth = distance[node]
        if max_depth is not None and depth >= max_depth:
            continue
        for other in adjacency[node]:
            if other in distance or (allowed is not None and other not in allowed):
                continue
            distance[other] = depth + 1
            queue.append(other)
    return distance


def bounded_oracle(adjacency, anchors, eligible, gold, budget, max_depth, state_limit=20000):
    """Best gold recovery over feasible paragraph selections, with a bounded search.

    Depth is the shortest path through selected paragraphs. This can improve on
    the runtime frontier's recorded depth, so the oracle is a planning upper bound.
    """
    anchors = frozenset(anchors)
    missing = set(gold) - anchors
    reachable = set(distances(adjacency, anchors, eligible, max_depth))
    upper = min(budget, len(missing & reachable))
    best, seen, truncated = 0, set(), False
    stack = [frozenset()]
    while stack and best < upper:
        selected = stack.pop()
        if selected in seen:
            continue
        if len(seen) >= state_limit:
            truncated = True
            break
        seen.add(selected)
        best = max(best, len(selected & missing))
        if len(selected) >= budget or best >= upper:
            continue
        active = anchors | selected
        depth = distances(adjacency, anchors, active, max_depth)
        options = {neighbor for node, d in depth.items() if d < max_depth
                   for neighbor in adjacency[node]
                   if neighbor in eligible and neighbor not in active}
        # Search gold nodes first, while retaining distractors that may bridge a path.
        for node in sorted(options, key=lambda p: (p in missing, p)):
            stack.append(selected | {node})
    return {"recovered": best, "upper_bound": upper,
            "exact": not truncated or best == upper, "states": len(seen)}


def analyze_question(row, graph, embeddings, retrieval, graph_config, gold, mode, budget,
                     state_limit=20000):
    ids = [p["id"] for p in row["paragraphs"]]
    gold = set(gold)
    if not gold <= set(ids):
        raise ValueError(f"Gold paragraph outside candidates for {row['id']}")
    if mode == "hybrid":
        ranked = score_candidates(row, embeddings, graph, retrieval, graph_config)
        semantic = {r["paragraph_id"]: r["semantic"] for r in ranked}
        ranked_ids = [r["paragraph_id"] for r in ranked]
    elif mode == "dense":
        scores = embeddings.scores(row["id"], ids)
        semantic = dict(zip(ids, map(float, scores)))
        ranked_ids = sorted(ids, key=lambda p: (-semantic[p], p))
    else:
        raise ValueError(mode)
    anchors = ranked_ids[:retrieval["top_k"]]
    initial = set(anchors)
    missing = gold - initial
    confidence = max((semantic[p] for p in anchors), default=0.0)
    threshold = dynamic_threshold(confidence, graph_config)
    eligible = {p for p in ids if max(0.0, semantic[p]) >= threshold} | initial
    raw, filtered = candidate_adjacency(graph, ids, graph_config["hub_degree"])
    raw_reach = set(distances(raw, anchors))
    hub_reach = set(distances(filtered, anchors))
    sem_reach = set(distances(filtered, anchors, eligible))
    depth_reach = set(distances(filtered, anchors, eligible, graph_config["max_depth"]))
    oracle = bounded_oracle(filtered, anchors, eligible, gold, budget,
                            graph_config["max_depth"], state_limit)
    frontier = GraphFrontier(graph, ids, anchors, semantic, graph_config, confidence)
    initial_frontier = sorted(frontier.items.values(), key=lambda x: (-x.score, x.depth, x.paragraph_id))
    first_gold_rank = next((i for i, item in enumerate(initial_frontier, 1)
                            if item.paragraph_id in missing), None)
    actions = []
    gold_available_steps = gold_skipped_steps = 0
    for _ in range(budget):
        available = set(frontier.items) & missing
        item = frontier.expand()
        if item is None:
            break
        gold_available_steps += int(bool(available))
        gold_skipped_steps += int(bool(available) and item.paragraph_id not in gold)
        actions.append({"id": item.paragraph_id, "depth": item.depth,
                        "score": item.score, "supporting": item.paragraph_id in gold,
                        "gold_available": len(available)})
    found = frontier.visited
    added = found - initial
    recovered = added & gold
    def ratio(n, d):
        return n / d if d else 0.0
    def f1(found_ids):
        return ratio(2 * len(found_ids & gold), len(found_ids) + len(gold))
    metrics = {
        "initial_sufficient": float(not missing),
        "initial_recall": ratio(len(initial & gold), len(gold)),
        "initial_precision": ratio(len(initial & gold), len(initial)),
        "initial_f1": f1(initial),
        "anchor_recall_ceiling": ratio(min(len(anchors), len(gold)), len(gold)),
        "missing_count": len(missing),
        "raw_reachable_missing": len(missing & raw_reach),
        "hub_reachable_missing": len(missing & hub_reach),
        "semantic_reachable_missing": len(missing & sem_reach),
        "depth_reachable_missing": len(missing & depth_reach),
        "disconnected_missing": len(missing - raw_reach),
        "hub_blocked_missing": len(missing & (raw_reach - hub_reach)),
        "semantic_blocked_missing": len(missing & (hub_reach - sem_reach)),
        "depth_blocked_missing": len(missing & (sem_reach - depth_reach)),
        "initial_frontier_size": len(initial_frontier),
        "initial_gold_frontier": sum(x.paragraph_id in missing for x in initial_frontier),
        "has_initial_gold_frontier": float(first_gold_rank is not None),
        "initial_gold_top1": float(first_gold_rank == 1),
        "gold_available_steps": gold_available_steps, "gold_skipped_steps": gold_skipped_steps,
        "actual_expansions": len(actions), "actual_recovered": len(recovered),
        "irrelevant_added": len(added - gold),
        "expansion_success_rate": ratio(len(recovered), len(added)),
        "recovered_all_missing": float(bool(missing) and missing <= found),
        "oracle_recovered": oracle["recovered"], "oracle_upper_bound": oracle["upper_bound"],
        "oracle_exact": float(oracle["exact"]),
        "ranking_gap": max(0, oracle["recovered"] - len(recovered)),
        "final_recall": ratio(len(found & gold), len(gold)),
        "final_precision": ratio(len(found & gold), len(found)),
        "final_f1": f1(found), "f1_delta": f1(found) - f1(initial),
    }
    return {"question_id": row["id"], "anchor_mode": mode, "anchors": anchors,
            "gold_ids": sorted(gold), "missing_ids": sorted(missing),
            "raw_reachable_ids": sorted(raw_reach), "hub_reachable_ids": sorted(hub_reach),
            "semantic_reachable_ids": sorted(sem_reach), "depth_reachable_ids": sorted(depth_reach),
            "initial_frontier": [{"id": x.paragraph_id, "score": x.score} for x in initial_frontier],
            "first_gold_frontier_rank": first_gold_rank,
            "actions": actions, "oracle": oracle, "threshold": threshold, "metrics": metrics}
