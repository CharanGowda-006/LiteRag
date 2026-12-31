"""Dev-only policy validation. Gold labels are used solely by the evaluator."""
from collections import Counter
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np


def validation_ids(env, labels, config):
    ids = list(env.by_id)
    if any(qid not in labels or not labels[qid]["supporting_ids"] for qid in ids):
        raise ValueError("Validation requires nonempty supporting labels")
    limit = config.get("max_questions")
    if limit is not None:
        if limit < 1:
            raise ValueError("Validation limit must be positive")
        if limit < len(ids):
            ids = sorted(random.Random(config["sample_seed"]).sample(ids, limit))
    return ids


def aggregate(records):
    if not records:
        raise ValueError("No validation records")
    metrics = ("precision", "recall", "f1", "expansions", "retrieved_paragraphs",
               "retrieved_tokens", "edges_examined", "episode_length", "return",
               "initial_sufficient", "recovered_all_missing", "seconds")
    result = {"questions": len(records)}
    result.update({k: sum(r[k] for r in records) / len(records) for k in metrics})
    actions = Counter()
    for row in records:
        actions.update(row["actions"])
    count = sum(actions.values())
    result["expand_frequency"] = actions["expand"] / count if count else 0
    result["stop_frequency"] = actions["stop"] / count if count else 0
    return result


def write_traces(path, records):
    with Path(path).open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, allow_nan=False) + "\n")


def evaluate_policy(model, env, labels, config, trace_path=None, return_records=False):
    """Run deterministic policy actions on gold-free observations."""
    ids = validation_ids(env, labels, config)
    records = []
    for qid in ids:
        start = perf_counter()
        obs, info = env.reset(options={"question_id": qid})
        initial = set(info["initial_ids"])
        actions, total_return, steps, components = Counter(), 0., 0, []
        while True:
            action, _ = model.predict(obs, deterministic=True)
            action = int(np.asarray(action).reshape(-1)[0])
            actions["expand" if action == 1 else "stop"] += 1
            obs, reward, done, truncated, info = env.step(action)
            total_return += reward
            steps += 1
            components.append(info.get("reward_components", {}))
            if done or truncated:
                break
            if steps > env.budget:
                raise RuntimeError("Validation episode exceeded its budget")
        gold = set(labels[qid]["supporting_ids"])
        found = set(info["evidence_ids"])
        hits = len(found & gold)
        precision, recall = hits / max(1, len(found)), hits / len(gold)
        record = {"question_id": qid, "hop_count": labels[qid]["hop_count"],
                  "precision": precision, "recall": recall,
                  "f1": 2 * hits / max(1, len(found) + len(gold)),
                  "expansions": info["expansions"], "retrieved_paragraphs": len(found),
                  "retrieved_tokens": sum(env.prepared.token_sizes[p] for p in found),
                  "edges_examined": info["edges_examined"], "episode_length": steps,
                  "return": total_return, "initial_sufficient": float(gold <= initial),
                  "recovered_all_missing": float(bool(gold - initial) and gold <= found),
                  "seconds": perf_counter() - start, "actions": dict(actions),
                  "initial_ids": info["initial_ids"], "evidence_ids": info["evidence_ids"],
                  "action_trace": info["action_trace"], "reward_components": components,
                  "termination_reason": info["termination_reason"]}
        records.append(record)
    overall = aggregate(records)
    overall["objective"] = overall["f1"] - config["expansion_cost"] * overall["expansions"]
    by_hop = {str(hop): aggregate([r for r in records if r["hop_count"] == hop])
              for hop in sorted({r["hop_count"] for r in records})}
    if trace_path:
        write_traces(trace_path, records)
    report = {"overall": overall, "by_hop": by_hop}
    return (report, records) if return_records else report
