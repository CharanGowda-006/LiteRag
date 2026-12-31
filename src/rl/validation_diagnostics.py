"""Gold-aware analysis of saved dev traces, separate from policy observations."""
from collections import Counter
import csv
import json
from pathlib import Path

from src.data.dataset import iter_jsonl
from src.graph.expansion import GraphFrontier
from .experiments import write_json


def trace_counts(trace, gold):
    initial, final = set(trace["initial_ids"]), set(trace["evidence_ids"])
    actions = trace["action_trace"]
    stops = [a for a in actions if a["action"] == 0]
    expansions = [a["expanded_id"] for a in actions if a["expanded_id"] is not None]
    missing, added = set(gold) - initial, final - initial
    return {"questions": 1, "initially_incomplete": int(bool(missing)),
            "stop_immediate": int(bool(actions) and actions[0]["action"] == 0),
            "all_actions_expand": int(bool(actions) and all(a["action"] == 1 for a in actions)),
            "explicit_stops": len(stops), "sufficient_stops": len(stops) * int(set(gold) <= final),
            "expansions": len(expansions), "supporting_expansions": len(added & set(gold)),
            "irrelevant_expansions": len(added - set(gold)),
            "any_recovered": int(bool(missing & final)),
            "all_recovered": int(bool(missing) and missing <= final),
            "budget_termination": int(trace["termination_reason"] == "budget"),
            "empty_termination": int(trace["termination_reason"] == "empty_frontier")}


def summarize_counts(counts):
    def ratio(a, b):
        return a / b if b else 0.
    result = {**dict(counts),
            "stop_immediate_fraction": ratio(counts["stop_immediate"], counts["questions"]),
            "all_expand_fraction": ratio(counts["all_actions_expand"], counts["questions"]),
            "stop_sufficiency_accuracy": ratio(counts["sufficient_stops"], counts["explicit_stops"]),
            "expansion_success_rate": ratio(counts["supporting_expansions"], counts["expansions"]),
            "conditional_any_recovery": ratio(counts["any_recovered"], counts["initially_incomplete"]),
            "conditional_full_recovery": ratio(counts["all_recovered"], counts["initially_incomplete"])}
    if counts.get("stops_checked", 0):
        result.update({"stop_with_gold_frontier_fraction": ratio(counts["stop_with_gold_frontier"], counts["stops_checked"]),
                       "stop_with_gold_top1_fraction": ratio(counts["stop_with_gold_top1"], counts["stops_checked"]),
                       "stop_with_no_frontier_fraction": ratio(counts["stop_with_no_frontier"], counts["stops_checked"])})
    return result


def frontier_stop_counts(trace, row, bundle, graph_config):
    """Replay the saved actions to measure immediate opportunities at explicit STOP."""
    ids = [p["id"] for p in row["paragraphs"]]
    semantic = dict(zip(ids, map(float, bundle["embeddings"].scores(row["id"], ids))))
    anchors = trace["initial_ids"]
    frontier = GraphFrontier(bundle["graph"], ids, anchors, semantic, graph_config,
                             max((semantic[p] for p in anchors), default=0))
    gold = bundle["labels"][row["id"]]["supporting_ids"]
    counts = Counter({"stops_checked": 0, "stop_with_gold_frontier": 0,
                      "stop_with_gold_top1": 0, "stop_with_no_frontier": 0})
    for action in trace["action_trace"]:
        if action["action"] == 0:
            counts["stops_checked"] += 1
            counts["stop_with_gold_frontier"] += int(bool(set(frontier.items) & gold))
            top = frontier.peek()
            counts["stop_with_gold_top1"] += int(top is not None and top.paragraph_id in gold)
            counts["stop_with_no_frontier"] += int(top is None)
            break
        if action["expanded_id"] is not None:
            item = frontier.expand()
            if item is None or item.paragraph_id != action["expanded_id"]:
                raise ValueError(f"Frontier replay mismatch for {row['id']}")
    return counts


def analyze(run_dir, samples, bundle=None, graph_config=None):
    run_dir = Path(run_dir)
    labels = {r["id"]: r for r in iter_jsonl(Path(samples) / "dev.labels.jsonl")}
    inputs = {r["id"]: r for r in bundle["rows"]} if bundle else {}
    rows = []
    for directory in sorted(run_dir.glob("seed-*")):
        seed = int(directory.name.removeprefix("seed-"))
        for selection in ("best", "final"):
            path = directory / f"{selection}-validation-traces.jsonl"
            groups = {"all": Counter()}
            for trace in iter_jsonl(path):
                label = labels[trace["question_id"]]
                counts = trace_counts(trace, label["supporting_ids"])
                if bundle:
                    counts.update(frontier_stop_counts(trace, inputs[trace["question_id"]], bundle, graph_config))
                groups["all"].update(counts)
                groups.setdefault(str(label["hop_count"]), Counter()).update(counts)
            for hop, counts in groups.items():
                rows.append({"seed": seed, "selection": selection, "hop": hop, **summarize_counts(counts)})
    if not rows:
        raise ValueError("No saved seed validation traces found")
    write_json(run_dir / "policy-diagnostics.json", {
        "split": "dev", "rows": rows,
        "definitions": {
            "stop_sufficiency_accuracy": "Fraction of explicit STOP actions with all support retrieved.",
            "conditional_any_recovery": "Fraction of initially incomplete questions recovering any missing support.",
            "conditional_full_recovery": "Fraction of initially incomplete questions recovering all missing support.",
            "all_expand_fraction": "Fraction of episodes containing only EXPAND actions, including forced endings.",
            "stop_with_gold_frontier_fraction": "Fraction of explicit STOPs with an immediately eligible supporting paragraph."}})
    with (run_dir / "policy-diagnostics.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return [r for r in rows if r["hop"] == "all"]
