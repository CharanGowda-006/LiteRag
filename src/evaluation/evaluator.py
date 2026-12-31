"""Unified, gold-isolated retrieval and answer evaluation."""
from collections import defaultdict
import csv
from dataclasses import asdict
import json
from pathlib import Path
import random
from time import perf_counter, time

import numpy as np

from src.data.dataset import iter_jsonl
from src.data.download import sha256
from src.generation.answer_generator import AnswerGenerator
from src.generation.context_builder import build_context
from src.graph.construction import graph_cache_matches, load_graph
from src.project_paths import resolve_checkpoint
from src.retrieval.baselines import MODES, retrieve
from src.retrieval.embeddings import EmbeddingStore, input_path
from src.retrieval.score_cache import ensure_score_cache
from src.rl.environment import GraphRetrievalEnv
from src.rl.reward import EvidenceReward
from .metrics import action_scores, answer_in_context, answer_scores, evidence_scores, recovery_scores
from .statistics import mean_std, paired_bootstrap

PAIRED_METRICS = ("objective", "f1", "precision", "recall", "precision_at_k", "recall_at_k",
                  "mrr_at_k", "ndcg_at_k", "expansions", "retrieved_tokens",
                  "answer_em", "answer_f1", "recovered_all")
COUNT_FIELDS = {"expand_count", "stop_count"}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def load_evaluation_bundle(root, samples, split, retrieval, graph_config):
    root, samples = Path(root), Path(samples)
    source, label_path = input_path(samples, split), samples / f"{split}.labels.jsonl"
    ep = root / retrieval["embedding_dir"] / f"{split}.npz"
    gp = root / graph_config["graph_dir"] / f"{split}.pickle"
    scores = ensure_score_cache(source, ep)
    embeddings = EmbeddingStore(ep, source, retrieval, score_cache=scores)
    meta = json.loads(gp.with_suffix(".json").read_text(encoding="utf-8"))
    # The graph builder records its resolved directory, while experiment configs
    # may retain a project-relative path.
    construction_config = dict(graph_config, graph_dir=str((root / graph_config["graph_dir"]).resolve()))
    expected = {"schema": 1, "source_sha256": sha256(source), "config": construction_config}
    # Storage locations can change when the project is copied.
    meta["config"]["graph_dir"] = construction_config["graph_dir"]
    if graph_config["semantic_edges"]:
        expected["embedding_sha256"] = sha256(ep)
    if not graph_cache_matches(meta, expected):
        raise ValueError("Graph construction differs from the experiment configuration")
    graph = load_graph(gp, source)
    rows = list(iter_jsonl(source))
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected nonempty, unique question IDs")
    labels = {r["id"]: r for r in iter_jsonl(label_path)} if label_path.exists() else {}
    for row in rows:
        label = labels.get(row["id"], {})
        if label.get("has_gold") and (not label.get("supporting_ids") or
                not set(label["supporting_ids"]) <= {p["id"] for p in row["paragraphs"]}):
            raise ValueError(f"Invalid supporting labels for {row['id']}")
    provenance = {"questions": len(rows), "inputs_sha256": sha256(source),
                  "labels_sha256": sha256(label_path) if label_path.exists() else None,
                  "graph_sha256": sha256(gp), "embeddings_sha256": sha256(ep),
                  "scores_sha256": sha256(scores)}
    return {"rows": rows, "labels": labels, "embeddings": embeddings, "graph": graph,
            "provenance": provenance}


def baseline_actions(result):
    """Represent forced termination without counting it as a policy decision."""
    actions = []
    for a in result["actions"]:
        if a["action"] == "EXPAND":
            actions.append({**a, "action": 1, "expanded_id": a["paragraph_id"], "reason": None})
        else:
            reason = a["reason"]
            if reason in ("budget", "empty_frontier"):
                if actions:
                    actions[-1]["reason"] = reason
                else:
                    actions.append({"action": 0, "expanded_id": None, "reason": reason, "forced": True})
            else:
                actions.append({**a, "action": 0, "expanded_id": None})
    return actions


def retrieve_policy(model, env, qid):
    start = perf_counter()
    obs, info = env.reset(options={"question_id": qid})
    for _ in range(env.budget + 2):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, truncated, info = env.step(int(np.asarray(action).reshape(-1)[0]))
        if done or truncated:
            break
    else:
        raise RuntimeError("Policy exceeded expansion budget")
    elapsed = perf_counter() - start
    row = env.prepared.row
    return {"question_id": qid, "initial_ids": info["initial_ids"],
            "evidence_ids": info["evidence_ids"], "actions": info["action_trace"],
            "expansions": info["expansions"], "edges_examined": info["edges_examined"],
            "retrieved_tokens": sum(env.prepared.token_sizes[p] for p in info["evidence_ids"]),
            "retrieval_seconds": elapsed, "graph_seconds": env.frontier.traversal_seconds,
            "termination_reason": info["termination_reason"]}


def replay_reward(qid, initial, actions, reward):
    """Score recorded decisions after retrieval has finished."""
    evidence, components, total = list(initial), [], 0.
    for i, action in enumerate(actions):
        before = list(evidence)
        pid = action.get("expanded_id")
        if pid is not None:
            evidence.append(pid)
        transition = {"question_id": qid, "action": action["action"],
                      "before_ids": before, "after_ids": list(evidence), "expanded_id": pid,
                      "new_tokens": action.get("new_tokens", 0),
                      "edges_examined": action.get("edges_examined", 0),
                      "terminated": i == len(actions) - 1}
        value, parts = reward(transition)
        total += value
        components.append(parts)
    return total, components


def score_question(row, label, result, actions, context, generation, k, reward):
    paragraphs = {p["id"]: p for p in row["paragraphs"]}
    ids, initial = result["evidence_ids"], result["initial_ids"]
    metrics = {"expansions": result["expansions"], "retrieved_paragraphs": len(ids),
               "retrieved_tokens": result["retrieved_tokens"],
               "retrieval_seconds": result["retrieval_seconds"],
               "graph_seconds": result["graph_seconds"], "edges_examined": result["edges_examined"],
               "context_tokens": context.token_count,
               "generation_seconds": generation["generation_seconds"] if generation else None,
               "original_generation_seconds": generation["original_generation_seconds"] if generation else None,
               "generation_cache_hit": float(generation["cache_hit"]) if generation else None,
               "estimated_api_cost": generation["estimated_api_cost"] if generation else None,
               "actual_api_cost": generation["actual_api_cost"] if generation else None,
               **action_scores(actions)}
    components = []
    if label and label.get("has_gold"):
        gold = set(label["supporting_ids"])
        answers = [label.get("answer")] + (label.get("answer_aliases") or [])
        metrics.update(evidence_scores(ids, gold, k))
        metrics.update(recovery_scores(initial, ids, gold))
        retrieved_text = "\n".join(paragraphs[p]["title"] + " " + paragraphs[p]["text"] for p in ids)
        metrics["answer_in_retrieved_context"] = answer_in_context(retrieved_text, answers)
        metrics["answer_in_supplied_context"] = answer_in_context(context.text, answers)
        metrics.update(answer_scores(generation["answer"], answers) if generation else
                       {"answer_em": None, "answer_f1": None})
        metrics.update(action_scores(actions, gold))
        current, stop_correct, stop_total, useful = set(initial), 0, 0, 0
        for action in actions:
            if action["action"] == 0 and not action.get("forced"):
                stop_total += 1
                stop_correct += int(gold <= current)
            pid = action.get("expanded_id")
            if pid is not None:
                useful += int(pid in gold and pid not in current)
                current.add(pid)
        metrics["stop_accuracy"] = stop_correct / stop_total if stop_total else None
        metrics["_stop_correct"], metrics["_stop_total"] = stop_correct, stop_total
        metrics["_useful_expansions"] = useful
        if reward:
            metrics["cumulative_reward"], components = replay_reward(row["id"], initial, actions, reward)
    return metrics, components


def aggregate(records):
    if not records:
        return {}
    metrics = [r["metrics"] for r in records]
    keys = sorted({key for m in metrics for key in m if not key.startswith("_")})
    result = {"questions": len(records)}
    for key in keys:
        result[key] = mean_std([m.get(key) for m in metrics])["mean"]
    expands = sum(m["expand_count"] for m in metrics)
    stops = sum(m["stop_count"] for m in metrics)
    result["expand_frequency"] = expands / (expands + stops) if expands + stops else None
    result["stop_frequency"] = stops / (expands + stops) if expands + stops else None
    if expands:
        result["expansion_execution_rate"] = sum(m["expansion_execution_rate"] * m["expand_count"]
                                                for m in metrics if m["expand_count"]) / expands
    if any("_stop_total" in m for m in metrics):
        labeled_expands = sum(m["expand_count"] for m in metrics if "_useful_expansions" in m)
        result["expansion_success_rate"] = (sum(m["_useful_expansions"] for m in metrics
                                                if "_useful_expansions" in m) / labeled_expands
                                            if labeled_expands else None)
        stop_total = sum(m.get("_stop_total", 0) for m in metrics)
        result["stop_accuracy"] = sum(m.get("_stop_correct", 0) for m in metrics) / stop_total if stop_total else None
        missing = sum(m.get("initial_missing", 0) for m in metrics)
        result["recovery_given_initial_miss"] = (sum(m.get("recovered_all", 0) for m in metrics) / missing
                                                 if missing else None)
    return result


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def paired_comparisons(records, seeds, settings):
    """Average seed-specific scores per question before paired resampling."""
    by_method = {method: {r["question_id"]: r["metrics"] for r in rows}
                 for method, rows in records.items()}
    ppo = [by_method[f"ppo_seed_{s}"] for s in seeds]
    rows = []
    for baseline in [m for m in records if not m.startswith("ppo_seed_")]:
        for metric in PAIRED_METRICS:
            left = {}
            for qid in ppo[0]:
                values = [seed[qid].get(metric) for seed in ppo]
                left[qid] = mean_std(values)["mean"] if all(v is not None for v in values) else None
            right = {qid: m.get(metric) for qid, m in by_method[baseline].items()}
            result = paired_bootstrap(left, right, settings["bootstrap_samples"],
                                      settings["bootstrap_seed"], settings["confidence_level"])
            if result["n"]:
                rows.append({"comparison": f"ppo_mean minus {baseline}", "metric": metric, **result})
    return rows


def run_comparison(root, samples, split, run_dir, output, baseline_config, settings,
                   seeds=None, checkpoint_root=None, provider=None, no_generation=False,
                   include_random=False, limit=None, sample_seed=None):
    """Compare identical questions, artifacts and answer generation settings."""
    import torch
    from src.rl.policy import load_policy

    if split not in ("dev", "test", "holdout") or (limit is not None and limit < 1):
        raise ValueError("Expected dev/test/holdout and a positive optional limit")
    if split == "holdout":
        from src.data.holdout import verify_holdout
        verify_holdout(samples)
    root, run_dir, output = Path(root), Path(run_dir), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Evaluation directory is not empty: {output}")
    experiment = json.loads((run_dir / "experiment.json").read_text(encoding="utf-8"))
    if experiment["status"] != "completed":
        raise ValueError("A completed training experiment is required")
    config, retrieval, graph_config = (experiment[k] for k in ("rl_config", "retrieval", "graph"))
    seeds = list(experiment["seeds"] if seeds is None else seeds)
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(experiment["seeds"]):
        raise ValueError("Select unique seeds from the training experiment")
    bundle = load_evaluation_bundle(root, samples, split, retrieval, graph_config)
    if split == "dev" and bundle["provenance"] != experiment["provenance"]["dev"]:
        raise ValueError("Development artifacts differ from the training experiment")
    rows = bundle["rows"]
    if limit and limit < len(rows):
        if sample_seed is None:
            rows = rows[:limit]
        else:
            indices = sorted(random.Random(sample_seed).sample(range(len(rows)), limit))
            rows = [rows[i] for i in indices]
    labels = bundle["labels"]
    baseline_config = dict(baseline_config, max_expansions=config["max_expansions"])
    modes = list(MODES) + (["random"] if include_random else [])
    methods = modes + [f"ppo_seed_{s}" for s in seeds]
    checkpoints, models = {}, {}
    torch.set_num_threads(int(config["ppo"]["torch_threads"]))
    for seed in seeds:
        manifest = json.loads((run_dir / f"seed-{seed}" / "manifest.json").read_text(encoding="utf-8"))
        seed_config = dict(config, seed=seed)
        if (manifest["status"] != "completed" or manifest["rl_config"] != seed_config or
                manifest["retrieval"] != retrieval or manifest["graph"] != graph_config or
                manifest["provenance"] != experiment["provenance"]):
            raise ValueError(f"Inconsistent training manifest for seed {seed}")
        directory = (Path(checkpoint_root) / f"seed-{seed}" if checkpoint_root else
                     resolve_checkpoint(root, manifest["checkpoint_directory"]))
        checkpoint = directory / "best_policy.zip"
        checkpoints[str(seed)] = {"path": str(checkpoint.resolve()), "sha256": sha256(checkpoint)}
        models[seed] = load_policy(checkpoint)
    # Match baseline timing by preparing anchors afresh for every policy.
    env = GraphRetrievalEnv(rows, bundle["embeddings"], bundle["graph"], retrieval, graph_config,
                            dict(config, episode_cache_size=0))
    selected_provider = provider or settings["provider"]
    generator = None if no_generation else AnswerGenerator(
        selected_provider, settings, root / settings["generation_cache"])
    gold = {r["id"]: set(labels[r["id"]]["supporting_ids"]) for r in rows
            if labels.get(r["id"], {}).get("has_gold")}
    reward = EvidenceReward(gold, config["reward"], config["ppo"]["gamma"]) if gold else None
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version": 1, "status": "running", "created_unix": time(),
                "split": split, "limit": limit, "sample_seed": sample_seed,
                "policy_episode_cache_size": 0, "questions": len(rows), "labeled_questions": len(gold),
                "methods": methods, "seeds": seeds, "checkpoints": checkpoints,
                "training_experiment_sha256": sha256(run_dir / "experiment.json"),
                "provenance": bundle["provenance"], "retrieval": retrieval, "graph": graph_config,
                "rl_config": config, "baseline_config": baseline_config, "evaluation_config": settings,
                "provider": None if no_generation else selected_provider,
                "bootstrap_unit": "question; PPO scores averaged across selected seeds per question"}
    write_json(output / "manifest.json", manifest)
    records = defaultdict(list)
    start = perf_counter()
    try:
        with (output / "traces.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                qid = row["id"]
                ids = [p["id"] for p in row["paragraphs"]]
                semantic = dict(zip(ids, map(float, bundle["embeddings"].scores(qid, ids))))
                for method in methods:
                    if method.startswith("ppo_seed_"):
                        result = retrieve_policy(models[int(method.removeprefix("ppo_seed_"))], env, qid)
                        actions = result["actions"]
                    else:
                        result = retrieve(row, bundle["embeddings"], bundle["graph"], retrieval,
                                          graph_config, baseline_config, method)
                        actions = baseline_actions(result)
                    context = build_context(row, result["evidence_ids"], bundle["graph"], semantic,
                        settings["context_token_budget"], settings["relationship_budget_fraction"],
                        graph_config["hub_degree"])
                    generation = generator.generate(row["question"], context.text) if generator else None
                    metrics, components = score_question(row, labels.get(qid), result, actions, context,
                                                          generation, retrieval["top_k"], reward)
                    if "f1" in metrics:
                        metrics["objective"] = metrics["f1"] - config["validation"]["expansion_cost"] * metrics["expansions"]
                    records[method].append({"question_id": qid, "hop_count": labels.get(qid, {}).get("hop_count"),
                                            "metrics": metrics})
                    trace = {"question_id": qid, "method": method, "hop_count": records[method][-1]["hop_count"],
                             "initial_ids": result["initial_ids"], "actions": actions,
                             "evidence_ids": result["evidence_ids"],
                             "supporting_ids": sorted(gold[qid]) if qid in gold else None,
                             "initial_missing_ids": sorted(gold[qid] - set(result["initial_ids"])) if qid in gold else None,
                             "original_indices": {p["id"]: p["original_indices"] for p in row["paragraphs"]
                                                  if p["id"] in result["evidence_ids"]},
                             "termination_reason": result.get("termination_reason") or actions[-1].get("reason"),
                             "context": asdict(context), "generation": generation,
                             "reward_components": components, "metrics": metrics}
                    stream.write(json.dumps(trace, ensure_ascii=False, allow_nan=False) + "\n")
        summaries = []
        for method in methods:
            data = records[method]
            summaries.append({"method": method, "hop_count": "all", **aggregate(data)})
            for hop in sorted({r["hop_count"] for r in data if r["hop_count"] is not None}):
                summaries.append({"method": method, "hop_count": hop,
                                  **aggregate([r for r in data if r["hop_count"] == hop])})
        write_csv(output / "summary.csv", summaries)
        write_json(output / "summary.json", summaries)
        seed_variation = {}
        for hop in ["all"] + sorted({r["hop_count"] for r in records[f"ppo_seed_{seeds[0]}"]
                                      if r["hop_count"] is not None}):
            seed_rows = [r for r in summaries if r["method"].startswith("ppo_seed_") and r["hop_count"] == hop]
            seed_variation[str(hop)] = {key: mean_std([r.get(key) for r in seed_rows])
                                        for key in seed_rows[0] if key not in ("method", "hop_count", "questions")}
        write_json(output / "ppo-seed-variation.json", seed_variation)
        comparisons = paired_comparisons(records, seeds, settings) if gold else []
        write_json(output / "paired-bootstrap.json", comparisons)
        write_csv(output / "paired-bootstrap.csv", comparisons)
        manifest.update({"status": "completed", "elapsed_seconds": perf_counter() - start})
        write_json(output / "manifest.json", manifest)
        return {"output": str(output), "split": split, "questions": len(rows), "methods": methods,
                "labeled_questions": len(gold), "elapsed_seconds": manifest["elapsed_seconds"]}
    except Exception as exc:
        manifest.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        write_json(output / "manifest.json", manifest)
        raise
    finally:
        env.close()
