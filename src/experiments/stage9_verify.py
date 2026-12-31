"""Verify frozen splits, trace arithmetic, checkpoints and prediction exports."""
import json
from pathlib import Path

from src.data.dataset import iter_jsonl
from src.data.download import sha256
from src.data.holdout import verify_holdout
from src.project_paths import resolve_checkpoint
from src.rl.experiments import write_json


def verify_stage9(root, samples, plan_dir, runs_dir, evaluation_dir, output):
    root, samples, plan_dir, runs_dir, evaluation_dir = map(Path,
        (root, samples, plan_dir, runs_dir, evaluation_dir))
    holdout = verify_holdout(samples)
    frozen = json.loads((plan_dir / "evaluation-plan.json").read_text(encoding="utf-8"))
    plan = frozen["training_plan"]
    settings = plan["settings"]
    base = root / settings["base_experiment"]
    jobs = [("holdout", "base-full", base)] + [
        ("holdout", j["name"], runs_dir / j["name"]) for j in plan["jobs"]] + [("test", "base-full", base)]
    expected = {split: {r["id"] for r in iter_jsonl(samples / f"{split}.inputs.jsonl")}
                for split in ("holdout", "test")}
    checks = []
    for split, name, training in jobs:
        directory = evaluation_dir / split / name
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if (manifest["status"] != "completed" or manifest["split"] != split or manifest["limit"] is not None or
                manifest["training_experiment_sha256"] != sha256(training / "experiment.json") or
                manifest["seeds"] != settings["seeds"]):
            raise ValueError(f"Evaluation manifest mismatch: {directory}")
        for checkpoint in manifest["checkpoints"].values():
            if sha256(resolve_checkpoint(root, checkpoint["path"])) != checkpoint["sha256"]:
                raise ValueError(f"Checkpoint changed: {checkpoint['path']}")
        seen = {method: set() for method in manifest["methods"]}
        for trace in iter_jsonl(directory / "traces.jsonl"):
            method, qid, metrics = trace["method"], trace["question_id"], trace["metrics"]
            if method not in seen or qid in seen[method]:
                raise ValueError(f"Duplicate or unknown trace: {method}/{qid}")
            seen[method].add(qid)
            evidence, initial = trace["evidence_ids"], trace["initial_ids"]
            if len(set(evidence)) != len(evidence) or not set(initial) <= set(evidence):
                raise ValueError(f"Invalid evidence trace: {qid}")
            if len(evidence) - len(initial) != metrics["expansions"]:
                raise ValueError(f"Expansion count mismatch: {qid}")
            if trace["context"]["token_count"] > frozen["evaluation"]["context_token_budget"]:
                raise ValueError(f"Context budget exceeded: {qid}")
            gold = trace["supporting_ids"]
            if split == "holdout":
                if not gold:
                    raise ValueError(f"Missing holdout labels: {qid}")
                f1 = 2 * len(set(evidence) & set(gold)) / (len(evidence) + len(gold))
                objective = f1 - manifest["rl_config"]["validation"]["expansion_cost"] * metrics["expansions"]
                if abs(metrics["f1"] - f1) > 1e-9 or abs(metrics["objective"] - objective) > 1e-9:
                    raise ValueError(f"Metric mismatch: {qid}")
            elif gold is not None or "f1" in metrics or "objective" in metrics:
                raise ValueError(f"Unexpected test gold metrics: {qid}")
        if any(ids != expected[split] for ids in seen.values()):
            raise ValueError(f"Question alignment mismatch: {directory}")
        if split == "test":
            for method in seen:
                predictions = list(iter_jsonl(directory / "predictions" / f"{method}.jsonl"))
                if len(predictions) != len(expected[split]) or {r["question_id"] for r in predictions} != expected[split]:
                    raise ValueError(f"Prediction export mismatch: {method}")
        checks.append({"split": split, "experiment": name, "methods": len(seen),
                       "questions_per_method": len(expected[split])})
    result = {"status": "passed", "holdout_questions": holdout["questions"], "evaluations": checks}
    write_json(output, result)
    return result
