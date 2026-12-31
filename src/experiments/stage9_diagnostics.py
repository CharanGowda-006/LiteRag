"""Post-evaluation coverage and stopping diagnostics for the frozen holdout."""
from collections import Counter
import json
from pathlib import Path

from src.evaluation.diagnostics import candidate_adjacency, distances
from src.evaluation.evaluator import load_evaluation_bundle
from src.graph.expansion import GraphFrontier, dynamic_threshold


def coverage(row, label, anchors, graph, semantic, config):
    ids = [p["id"] for p in row["paragraphs"]]
    gold, initial = set(label["supporting_ids"]), set(anchors)
    missing = gold - initial
    raw, hub = candidate_adjacency(graph, ids, config["hub_degree"])
    threshold = dynamic_threshold(max((semantic[p] for p in anchors), default=0), config)
    eligible = {p for p in ids if max(0., semantic[p]) >= threshold} | initial
    raw_reach = set(distances(raw, anchors))
    hub_reach = set(distances(hub, anchors))
    semantic_reach = set(distances(hub, anchors, eligible))
    depth_reach = set(distances(hub, anchors, eligible, config["max_depth"]))
    return {"question_id": row["id"], "hop_count": label["hop_count"],
            "initial_sufficient": int(not missing), "initial_recall": len(gold & initial) / len(gold),
            "missing": len(missing), "raw_reachable": len(missing & raw_reach),
            "hub_reachable": len(missing & hub_reach), "semantic_reachable": len(missing & semantic_reach),
            "depth_reachable": len(missing & depth_reach), "disconnected": len(missing - raw_reach),
            "hub_blocked": len(missing & (raw_reach - hub_reach)),
            "semantic_blocked": len(missing & (hub_reach - semantic_reach)),
            "depth_blocked": len(missing & (semantic_reach - depth_reach))}


def stop_opportunities(trace, row, gold, graph, semantic, config):
    ids = [p["id"] for p in row["paragraphs"]]
    anchors = trace["initial_ids"]
    frontier = GraphFrontier(graph, ids, anchors, semantic, config,
                             max((semantic[p] for p in anchors), default=0))
    counts = Counter({"stops": 0, "gold_frontier": 0, "gold_top1": 0, "empty_frontier": 0})
    for action in trace["actions"]:
        if action.get("forced"):
            continue
        if action["action"] == 0:
            counts["stops"] += 1
            counts["gold_frontier"] += int(bool(set(frontier.items) & gold))
            top = frontier.peek()
            counts["gold_top1"] += int(top is not None and top.paragraph_id in gold)
            counts["empty_frontier"] += int(top is None)
        elif action.get("expanded_id"):
            item = frontier.expand()
            if item is None or item.paragraph_id != action["expanded_id"]:
                raise ValueError(f"Frontier replay mismatch: {row['id']}")
    return counts


def analyze_holdout(root, samples, base_experiment, evaluation, output):
    base = json.loads((Path(root) / base_experiment / "experiment.json").read_text(encoding="utf-8"))
    bundle = load_evaluation_bundle(root, samples, "holdout", base["retrieval"], base["graph"])
    from src.data.holdout import verify_holdout
    verify_holdout(samples)
    rows = {r["id"]: r for r in bundle["rows"]}
    coverage_rows, stops = [], {}
    with (Path(evaluation) / "holdout/base-full/traces.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            trace = json.loads(line)
            method = trace["method"]
            if method != "never_expand" and not method.startswith("ppo_seed_"):
                continue
            qid = trace["question_id"]
            row, label = rows[qid], bundle["labels"][qid]
            ids = [p["id"] for p in row["paragraphs"]]
            semantic = dict(zip(ids, map(float, bundle["embeddings"].scores(qid, ids))))
            if method == "never_expand":
                coverage_rows.append(coverage(row, label, trace["initial_ids"], bundle["graph"],
                                              semantic, base["graph"]))
            else:
                counts = stop_opportunities(trace, row, set(label["supporting_ids"]), bundle["graph"],
                                            semantic, base["graph"])
                stops.setdefault(method, Counter()).update(counts)
    totals = Counter()
    for row in coverage_rows:
        totals.update({k: v for k, v in row.items() if k not in ("question_id", "hop_count", "initial_recall")})
    result = {"questions": len(coverage_rows), "coverage_totals": dict(totals),
              "mean_initial_recall": sum(r["initial_recall"] for r in coverage_rows) / len(coverage_rows),
              "stop_opportunities": {method: {**dict(c),
                  "gold_frontier_fraction": c["gold_frontier"] / c["stops"] if c["stops"] else None,
                  "gold_top1_fraction": c["gold_top1"] / c["stops"] if c["stops"] else None}
                  for method, c in stops.items()}}
    from src.experiments.stage9_reports import csv_rows
    from src.rl.experiments import write_json
    csv_rows(Path(output) / "coverage-by-question.csv", coverage_rows)
    write_json(Path(output) / "coverage-and-stop-opportunities.json", result)
    return result
