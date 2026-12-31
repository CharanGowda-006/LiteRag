"""Frozen Stage 9 experiment plan and multi-seed training orchestration."""
from copy import deepcopy
import json
from pathlib import Path

from src.data.download import sha256
from src.data.holdout import verify_holdout
from src.rl.experiments import train_seeds, write_json


def freeze_plan(root, samples, settings, plan_dir):
    root, plan_dir = Path(root), Path(plan_dir)
    holdout = verify_holdout(samples)
    base_dir = root / settings["base_experiment"]
    base_path = base_dir / "experiment.json"
    base = json.loads(base_path.read_text(encoding="utf-8"))
    seeds = settings["seeds"]
    variants, budgets = settings["reward_variants"], settings["expansion_budgets"]
    if (base["status"] != "completed" or not set(seeds) <= set(base["seeds"]) or
            len(seeds) < 3 or len(set(seeds)) != len(seeds) or
            set(variants) != {"evidence_only", "expansion_penalty", "token_cost", "full"} or
            set(budgets) != {1, 2, 4, 6} or settings["base_budget"] != base["rl_config"]["max_expansions"] or
            base["rl_config"]["reward"]["variant"] != "full" or
            holdout["questions"] != settings["holdout_size"] or holdout["seed"] != settings["holdout_seed"]):
        raise ValueError("Stage 9 settings do not match the frozen base experiment or holdout")
    jobs = [{"name": f"reward-{v}", "variant": v, "budget": settings["base_budget"]}
            for v in variants if v != "full"]
    jobs += [{"name": f"budget-{b}", "variant": "full", "budget": b}
             for b in budgets if b != settings["base_budget"]]
    plan = {"schema_version": 1, "settings": settings, "base_experiment_sha256": sha256(base_path),
            "holdout_inputs_sha256": holdout["inputs_sha256"], "holdout_labels_sha256": holdout["labels_sha256"],
            "jobs": jobs, "selection": "dev F1 minus fixed expansion cost; no holdout selection",
            "sensitivity": "retrain each budget with identical training and checkpoint-selection settings"}
    path = plan_dir / "plan.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != plan:
            raise ValueError("Existing Stage 9 plan differs; use a new experiment directory")
    else:
        plan_dir.mkdir(parents=True, exist_ok=True)
        write_json(path, plan)
    return plan, base


def train_stage9(root, samples, settings, plan_dir, runs_dir, checkpoints_dir):
    root, runs_dir, checkpoints_dir = map(Path, (root, runs_dir, checkpoints_dir))
    plan, base = freeze_plan(root, samples, settings, plan_dir)
    seeds = settings["seeds"]
    for job in plan["jobs"]:
        config = deepcopy(base["rl_config"])
        config["reward"]["variant"] = job["variant"]
        config["max_expansions"] = job["budget"]
        output, checkpoints = runs_dir / job["name"], checkpoints_dir / job["name"]
        manifest_path = output / "experiment.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (manifest["status"] == "completed" and manifest["rl_config"] == config and
                    manifest["retrieval"] == base["retrieval"] and manifest["graph"] == base["graph"] and
                    manifest["provenance"] == base["provenance"] and manifest["seeds"] == seeds and
                    all((checkpoints / f"seed-{s}" / "best_policy.zip").exists() for s in seeds)):
                print(f"Verified completed job {job['name']}", flush=True)
                continue
            raise ValueError(f"Incomplete or mismatched job: {output}")
        print(f"Training {job['name']} with seeds {seeds}", flush=True)
        train_seeds(root, samples, base["retrieval"], base["graph"], config, seeds, output, checkpoints)
        print(f"Completed {job['name']}", flush=True)
    return {"plan": str(Path(plan_dir) / "plan.json"), "jobs": len(plan["jobs"]), "seeds": seeds}


def freeze_evaluation(root, samples, settings, plan_dir, baselines, evaluation):
    """Record evaluation choices before examining any holdout outcomes."""
    plan, _ = freeze_plan(root, samples, settings, plan_dir)
    evaluation_plan = {"schema_version": 1, "training_plan": plan, "baselines": baselines,
                       "evaluation": evaluation, "provider": settings["answer_provider"],
                       "base_methods": ["dense_only", "never_expand", "always_expand",
                                        "heuristic_adaptive", "random", "ppo"],
                       "other_jobs_generation": False,
                       "primary_outcomes": ["f1", "recall", "precision", "expansions", "retrieved_tokens"],
                       "test_policy": "Official unlabeled test predictions and efficiency only",
                       "holdout_policy": "One frozen comparison; no tuning or checkpoint selection"}
    path = Path(plan_dir) / "evaluation-plan.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != evaluation_plan:
            raise ValueError("Existing evaluation plan differs")
    else:
        write_json(path, evaluation_plan)
    return evaluation_plan


def export_predictions(directory):
    directory = Path(directory)
    output = directory / "predictions"
    output.mkdir(exist_ok=True)
    streams = {}
    try:
        with (directory / "traces.jsonl").open(encoding="utf-8") as source:
            for line in source:
                trace = json.loads(line)
                method = trace["method"]
                if method not in streams:
                    streams[method] = (output / f"{method}.jsonl").open("x", encoding="utf-8")
                indices = sorted({i for group in trace["original_indices"].values() for i in group})
                record = {"question_id": trace["question_id"],
                          "answer": trace["generation"]["answer"] if trace["generation"] else None,
                          "supporting_paragraph_indices": indices}
                streams[method].write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        for stream in streams.values():
            stream.close()


def evaluate_stage9(root, samples, plan_dir, runs_dir, checkpoints_dir, output):
    from src.evaluation.evaluator import run_comparison

    root, plan_dir, runs_dir, checkpoints_dir, output = map(Path,
        (root, plan_dir, runs_dir, checkpoints_dir, output))
    frozen = json.loads((plan_dir / "evaluation-plan.json").read_text(encoding="utf-8"))
    plan = frozen["training_plan"]
    actual, base = freeze_plan(root, samples, plan["settings"], plan_dir)
    if actual != plan:
        raise ValueError("Frozen evaluation plan does not match training plan")
    settings, jobs = plan["settings"], plan["jobs"]
    # Verify every training job before opening the holdout for evaluation.
    for job in jobs:
        manifest = json.loads((runs_dir / job["name"] / "experiment.json").read_text(encoding="utf-8"))
        expected_config = deepcopy(base["rl_config"])
        expected_config["reward"]["variant"] = job["variant"]
        expected_config["max_expansions"] = job["budget"]
        if (manifest["status"] != "completed" or manifest["seeds"] != settings["seeds"] or
                manifest["rl_config"] != expected_config or manifest["retrieval"] != base["retrieval"] or
                manifest["graph"] != base["graph"] or manifest["provenance"] != base["provenance"]):
            raise ValueError(f"Training job is incomplete or inconsistent: {job['name']}")
    base_dir = root / settings["base_experiment"]
    evaluations = [("base-full", "holdout", base_dir, None, True, False)]
    evaluations += [(job["name"], "holdout", runs_dir / job["name"],
                     checkpoints_dir / job["name"], False, True) for job in jobs]
    evaluations += [("base-full", "test", base_dir, None, True, False)]
    for name, split, run, checkpoint_root, random_mode, no_generation in evaluations:
        destination = output / split / name
        manifest_path = destination / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (manifest["status"] == "completed" and manifest["split"] == split and
                    manifest["training_experiment_sha256"] == sha256(run / "experiment.json") and
                    manifest["evaluation_config"] == frozen["evaluation"] and
                    manifest["baseline_config"] == dict(frozen["baselines"],
                        max_expansions=json.loads((run / "experiment.json").read_text(encoding="utf-8"))[
                            "rl_config"]["max_expansions"]) and
                    manifest["seeds"] == settings["seeds"] and manifest["limit"] is None and
                    manifest["provider"] == (None if no_generation else frozen["provider"])):
                if split == "test" and not (destination / "predictions").exists():
                    export_predictions(destination)
                print(f"Verified evaluation {split}/{name}", flush=True)
                continue
            raise ValueError(f"Incomplete or mismatched evaluation: {destination}")
        print(f"Evaluating {split}/{name}", flush=True)
        run_comparison(root, samples, split, run, destination, frozen["baselines"], frozen["evaluation"],
                       settings["seeds"], checkpoint_root, frozen["provider"], no_generation, random_mode)
        if split == "test":
            export_predictions(destination)
    return {"output": str(output), "holdout_runs": len(jobs) + 1, "official_test": "predictions only"}
