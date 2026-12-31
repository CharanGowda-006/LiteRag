"""Command line entry point for adaptive graph retrieval research."""
import argparse
import json
from pathlib import Path

import yaml

from src.data.download import download
from src.data.inspection import inspect
from src.data.preprocess import preprocess, write_json

ROOT = Path(__file__).resolve().parent


def read_config(name, graph_path=None, rl_path=None):
    override = graph_path if name == "graph" else rl_path if name == "rl" else None
    path = Path(override) if override else ROOT / "configs" / f"{name}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def stage_two(args, dataset):
    from src.retrieval.embeddings import EmbeddingStore, build_embeddings, input_path
    from src.graph.construction import build_graph, load_graph
    from src.data.dataset import iter_jsonl
    from src.retrieval.anchors import select_anchors
    retrieval, graph = read_config("retrieval"), read_config("graph", args.graph_config)
    retrieval["embedding_dir"] = str(ROOT / retrieval["embedding_dir"])
    graph["graph_dir"] = str(ROOT / graph["graph_dir"])
    samples = dataset["samples_dir"]
    splits = getattr(args, "split", "dev")
    splits = ("train", "dev", "test") if splits == "all" else (splits,)
    if args.command == "embed":
        return {s: str(build_embeddings(samples, s, retrieval, args.force)) for s in splits}
    if args.command == "build-graph":
        return {s: str(build_graph(samples, s, graph, retrieval["embedding_dir"],
                                   retrieval, args.force)) for s in splits}
    split = "dev" if args.command == "tune-retrieval" else splits[0]
    source = input_path(samples, split)
    embeddings = EmbeddingStore(Path(retrieval["embedding_dir"]) / f"{split}.npz",
                                source, retrieval)
    g = load_graph(Path(graph["graph_dir"]) / f"{split}.pickle", source)
    if args.command == "tune-retrieval":
        from src.retrieval.tuning import tune
        result = tune(samples, embeddings, g, retrieval, graph, args.budget, args.cost)
        from src.data.preprocess import write_json
        target = ROOT / "results" / "tuning" / "dev.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        write_json(target, result)
        return result
    results = []
    for row in iter_jsonl(source):
        if args.question_id and row["id"] != args.question_id:
            continue
        results.append({"question_id": row["id"],
                        "anchors": select_anchors(row, embeddings, g, retrieval, graph)})
        if len(results) >= args.limit:
            break
    return results


def stage_three(args, dataset):
    from src.data.dataset import iter_jsonl
    from src.graph.construction import load_graph
    from src.retrieval.embeddings import EmbeddingStore, input_path
    from src.retrieval.baselines import MODES, retrieve
    from src.evaluation.baseline_validation import tune_heuristic, validate

    split = "dev" if args.command == "tune-heuristic" else args.split
    retrieval, graph, settings = (read_config(n, args.graph_config) for n in ("retrieval", "graph", "baselines"))
    if getattr(args, "max_expansions", None) is not None:
        settings["max_expansions"] = args.max_expansions
    if getattr(args, "top_k", None) is not None:
        retrieval["top_k"] = args.top_k
    source = input_path(dataset["samples_dir"], split)
    embeddings = EmbeddingStore(ROOT / retrieval["embedding_dir"] / f"{split}.npz", source, retrieval)
    g = load_graph(ROOT / graph["graph_dir"] / f"{split}.pickle", source)
    if args.command == "retrieve":
        for row in iter_jsonl(source):
            if not args.question_id or row["id"] == args.question_id:
                return retrieve(row, embeddings, g, retrieval, graph, settings, args.mode)
        raise ValueError(f"Question not found in {split}: {args.question_id}")
    if args.command == "tune-heuristic":
        result = tune_heuristic(dataset["samples_dir"], embeddings, g, retrieval, graph, settings)
        target = ROOT / "results" / "tuning" / "heuristic-dev.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        write_json(target, result)
        return result
    modes = list(args.modes or MODES)
    if args.include_random and "random" not in modes:
        modes.append("random")
    output = args.output or ROOT / "results" / "baselines" / args.run_name / split
    return validate(dataset["samples_dir"], split, embeddings, g, retrieval, graph,
                    settings, output, modes, args.limit)


def stage_four(args, dataset):
    from src.graph.construction import load_graph
    from src.retrieval.embeddings import EmbeddingStore, input_path
    from src.evaluation.diagnostic_reports import run_diagnostics

    retrieval, graph, baselines = (read_config(n, args.graph_config) for n in ("retrieval", "graph", "baselines"))
    if args.top_k is not None:
        retrieval["top_k"] = args.top_k
    for key in ("hub_degree", "threshold_low", "threshold_high", "max_depth"):
        value = getattr(args, key)
        if value is not None:
            graph[key] = value
    source = input_path(dataset["samples_dir"], args.split)
    embeddings = EmbeddingStore(ROOT / retrieval["embedding_dir"] / f"{args.split}.npz",
                                source, retrieval)
    g = load_graph(ROOT / graph["graph_dir"] / f"{args.split}.pickle", source)
    budget = baselines["max_expansions"] if args.budget is None else args.budget
    if args.command == "diagnose-sweep":
        from src.evaluation.diagnostic_sweep import run_sweep
        output = args.output or ROOT / "results" / "diagnostics" / "stage4" / "sweep-dev"
        return run_sweep(dataset["samples_dir"], embeddings, g, retrieval, graph,
                         read_config("diagnostics"), budget, output)
    modes = ("hybrid", "dense") if args.anchor == "both" else (args.anchor,)
    output = args.output or ROOT / "results" / "diagnostics" / "stage4" / args.split
    return run_diagnostics(dataset["samples_dir"], args.split, embeddings, g, retrieval,
                           graph, budget, output, modes, args.limit, args.state_limit)


def stage_five(args, dataset):
    from src.data.dataset import iter_jsonl
    from src.graph.construction import load_graph
    from src.retrieval.embeddings import EmbeddingStore, input_path
    from src.rl.environment import GraphRetrievalEnv
    from src.rl.check_environment import check_transitions

    retrieval, graph, config = (read_config(n, args.graph_config, args.rl_config)
                                for n in ("retrieval", "graph", "rl"))
    if args.budget is not None:
        config["max_expansions"] = args.budget
    source = input_path(dataset["samples_dir"], args.split)
    embeddings = EmbeddingStore(ROOT / retrieval["embedding_dir"] / f"{args.split}.npz",
                                source, retrieval)
    g = load_graph(ROOT / graph["graph_dir"] / f"{args.split}.pickle", source)
    env = GraphRetrievalEnv(iter_jsonl(source), embeddings, g, retrieval, graph, config)
    seed = config["seed"] if args.seed is None else args.seed
    result = check_transitions(env, args.episodes, seed)
    result.update({"split": args.split, "rl_config": config, "graph_config": graph})
    target = ROOT / "results" / "environment" / f"check-{args.split}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, result)
    return result


def stage_six(args, dataset):
    from src.data.dataset import iter_jsonl
    from src.data.download import sha256
    from src.graph.construction import load_graph
    from src.retrieval.embeddings import EmbeddingStore, input_path
    from src.retrieval.score_cache import ensure_score_cache

    if not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
        raise ValueError("run-name must be a single directory name")
    retrieval, graph, config = (read_config(n, args.graph_config, args.rl_config)
                                for n in ("retrieval", "graph", "rl"))
    for arg, key in (("timesteps", "total_timesteps"), ("rollout_steps", "rollout_steps"),
                     ("batch_size", "batch_size"), ("checkpoint_frequency", "checkpoint_frequency")):
        value = getattr(args, arg)
        if value is not None:
            config["ppo"][key] = value
    if args.reward_variant:
        config["reward"]["variant"] = args.reward_variant
    seed = config["seed"] if args.seed is None else args.seed
    config["seed"] = seed
    source = input_path(dataset["samples_dir"], "train")
    label_path = Path(dataset["samples_dir"]) / "train.labels.jsonl"
    graph_path = ROOT / graph["graph_dir"] / "train.pickle"
    embedding_path = ROOT / retrieval["embedding_dir"] / "train.npz"
    labels = {}
    for label in iter_jsonl(label_path):
        if not label.get("has_gold"):
            raise ValueError(f"Training label missing gold: {label['id']}")
        labels[label["id"]] = set(label["supporting_ids"])
    score_path = ensure_score_cache(source, embedding_path)
    embeddings = EmbeddingStore(embedding_path, source, retrieval, score_cache=score_path)
    g = load_graph(graph_path, source)
    rows = list(iter_jsonl(source))
    for row in rows:
        if row["id"] not in labels or not labels[row["id"]] <= {p["id"] for p in row["paragraphs"]}:
            raise ValueError(f"Invalid training support labels: {row['id']}")
    output = args.output or ROOT / "results" / "rl" / args.run_name / f"seed-{seed}"
    checkpoints = args.checkpoint_dir or ROOT / "checkpoints" / args.run_name / f"seed-{seed}"
    provenance = {"split": "train", "questions": len(rows), "inputs_sha256": sha256(source),
                  "labels_sha256": sha256(label_path), "graph_sha256": sha256(graph_path),
                  "embeddings_sha256": sha256(embedding_path), "scores_sha256": sha256(score_path)}
    from src.rl.train import train_ppo
    return train_ppo(rows, embeddings, g, retrieval, graph, config, labels, seed,
                     output, checkpoints, provenance)


def cache_scores(args, dataset):
    from src.retrieval.embeddings import input_path
    from src.retrieval.score_cache import ensure_score_cache
    retrieval = read_config("retrieval")
    splits = ("train", "dev", "test") if args.split == "all" else (args.split,)
    return {split: str(ensure_score_cache(input_path(dataset["samples_dir"], split),
                       ROOT / retrieval["embedding_dir"] / f"{split}.npz")) for split in splits}


def stage_seven(args, dataset):
    from src.rl.experiments import revalidate, train_seeds
    if args.command == "evaluate-rl":
        overrides = {"max_questions": args.validation_limit} if args.validation_limit is not None else None
        output = args.output or Path(args.run_dir) / "revalidation"
        return revalidate(ROOT, dataset["samples_dir"], args.run_dir, args.checkpoint, output, overrides)
    if not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
        raise ValueError("run-name must be a single directory name")
    retrieval, graph, config = (read_config(n, args.graph_config, args.rl_config)
                                for n in ("retrieval", "graph", "rl"))
    for arg, key in (("timesteps", "total_timesteps"), ("rollout_steps", "rollout_steps"),
                     ("batch_size", "batch_size"), ("checkpoint_frequency", "checkpoint_frequency")):
        value = getattr(args, arg)
        if value is not None:
            config["ppo"][key] = value
    if args.reward_variant:
        config["reward"]["variant"] = args.reward_variant
    if args.validation_frequency is not None:
        config["validation"]["frequency"] = args.validation_frequency
    if args.validation_limit is not None:
        config["validation"]["max_questions"] = args.validation_limit
    seeds = args.seeds or config["training_seeds"]
    output = args.output_root or ROOT / "results" / "rl" / args.run_name
    checkpoints = args.checkpoint_root or ROOT / "checkpoints" / args.run_name
    return train_seeds(ROOT, dataset["samples_dir"], retrieval, graph, config, seeds, output, checkpoints)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/dataset.yaml"))
    parser.add_argument("--graph-config", default=str(ROOT / "configs/graph.yaml"),
                        help="Graph configuration, including runtime frontier settings")
    parser.add_argument("--rl-config", default=str(ROOT / "configs/rl.yaml"),
                        help="Environment, reward and PPO configuration")
    sub = parser.add_subparsers(dest="command", required=True)
    get = sub.add_parser("download")
    get.add_argument("--archive", help="Use a local official ZIP instead of downloading")
    get.add_argument("--force", action="store_true")
    sub.add_parser("inspect")
    prep = sub.add_parser("preprocess")
    prep.add_argument("--seed", type=int)
    for split in ("train", "dev", "test"):
        prep.add_argument(f"--{split}-size", type=int)
    holdout = sub.add_parser("prepare-holdout", help="Freeze unused labeled development questions")
    holdout.add_argument("--size", type=int, default=500)
    holdout.add_argument("--seed", type=int, default=20261229)
    for command in ("embed", "build-graph", "anchors"):
        p = sub.add_parser(command)
        p.add_argument("--split", choices=("train", "dev", "test", "holdout", "all")
                       if command != "anchors" else ("train", "dev", "test", "holdout"),
                       default="all" if command != "anchors" else "dev")
        if command == "anchors":
            p.add_argument("--question-id")
            p.add_argument("--limit", type=int, default=3)
        else:
            p.add_argument("--force", action="store_true")
    tune = sub.add_parser("tune-retrieval")
    tune.add_argument("--budget", type=int, default=4)
    tune.add_argument("--cost", type=float, default=0.02)
    modes = ("dense_only", "never_expand", "always_expand", "heuristic_adaptive", "random")
    single = sub.add_parser("retrieve")
    single.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    single.add_argument("--mode", choices=modes, required=True)
    single.add_argument("--question-id")
    single.add_argument("--max-expansions", type=int)
    single.add_argument("--top-k", type=int)
    baseline = sub.add_parser("evaluate-baselines")
    baseline.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    baseline.add_argument("--modes", choices=modes, nargs="+")
    baseline.add_argument("--include-random", action="store_true")
    baseline.add_argument("--max-expansions", type=int)
    baseline.add_argument("--top-k", type=int)
    baseline.add_argument("--limit", type=int)
    baseline.add_argument("--run-name", default="stage3")
    baseline.add_argument("--output", help="Override the result directory")
    sub.add_parser("tune-heuristic")
    diagnostic = sub.add_parser("diagnose")
    diagnostic.add_argument("--split", choices=("train", "dev"), default="dev")
    diagnostic.add_argument("--anchor", choices=("hybrid", "dense", "both"), default="both")
    diagnostic.add_argument("--budget", type=int)
    diagnostic.add_argument("--top-k", type=int)
    diagnostic.add_argument("--hub-degree", type=int)
    diagnostic.add_argument("--threshold-low", type=float)
    diagnostic.add_argument("--threshold-high", type=float)
    diagnostic.add_argument("--max-depth", type=int)
    diagnostic.add_argument("--state-limit", type=int, default=20000)
    diagnostic.add_argument("--limit", type=int)
    diagnostic.add_argument("--output")
    sweep = sub.add_parser("diagnose-sweep")
    sweep.set_defaults(split="dev", top_k=None, hub_degree=None, threshold_low=None,
                       threshold_high=None, max_depth=None)
    sweep.add_argument("--budget", type=int)
    sweep.add_argument("--output")
    check = sub.add_parser("check-env")
    check.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    check.add_argument("--episodes", type=int, default=20)
    check.add_argument("--seed", type=int)
    check.add_argument("--budget", type=int)
    train = sub.add_parser("train-rl")
    train.add_argument("--run-name", default="ppo")
    train.add_argument("--seed", type=int)
    train.add_argument("--timesteps", type=int)
    train.add_argument("--rollout-steps", type=int)
    train.add_argument("--batch-size", type=int)
    train.add_argument("--checkpoint-frequency", type=int)
    train.add_argument("--reward-variant", choices=("evidence_only", "expansion_penalty", "token_cost", "full"))
    train.add_argument("--output", help="New directory for logs and configuration")
    train.add_argument("--checkpoint-dir", help="New directory for policy checkpoints")
    score = sub.add_parser("cache-scores")
    score.add_argument("--split", choices=("train", "dev", "test", "holdout", "all"), default="all")
    seeds = sub.add_parser("train-seeds")
    seeds.add_argument("--run-name", default="stage7")
    seeds.add_argument("--seeds", type=int, nargs="+")
    seeds.add_argument("--timesteps", type=int)
    seeds.add_argument("--rollout-steps", type=int)
    seeds.add_argument("--batch-size", type=int)
    seeds.add_argument("--checkpoint-frequency", type=int)
    seeds.add_argument("--reward-variant", choices=("evidence_only", "expansion_penalty", "token_cost", "full"))
    seeds.add_argument("--validation-frequency", type=int)
    seeds.add_argument("--validation-limit", type=int)
    seeds.add_argument("--output-root")
    seeds.add_argument("--checkpoint-root")
    evaluate = sub.add_parser("evaluate-rl")
    evaluate.add_argument("--run-dir", required=True, help="Training seed directory containing manifest.json")
    evaluate.add_argument("--checkpoint")
    evaluate.add_argument("--output")
    evaluate.add_argument("--validation-limit", type=int)
    analysis = sub.add_parser("analyze-validation")
    analysis.add_argument("--run-dir", required=True, help="Multi-seed experiment directory")
    analysis.add_argument("--with-frontier", action="store_true", help="Replay dev graph frontiers at STOP")
    compare = sub.add_parser("compare", help="Unified retrieval and answer evaluation")
    compare.add_argument("--run-dir", default=str(ROOT / "results/rl/stage7"),
                         help="Completed multi-seed training experiment")
    compare.add_argument("--checkpoint-root", help="Override root containing seed-N checkpoints")
    compare.add_argument("--evaluation-config", help="Override configs/evaluation.yaml")
    compare.add_argument("--split", choices=("dev", "test", "holdout"), default="dev")
    compare.add_argument("--seeds", type=int, nargs="+")
    compare.add_argument("--provider", choices=("extractive", "local-hf", "gemini"))
    compare.add_argument("--no-generation", action="store_true")
    compare.add_argument("--include-random", action="store_true")
    compare.add_argument("--context-budget", type=int)
    compare.add_argument("--bootstrap-samples", type=int)
    compare.add_argument("--limit", type=int, help="Evaluate the first N questions for a smoke test")
    compare.add_argument("--sample-seed", type=int, help="Sample N questions reproducibly when using --limit")
    compare.add_argument("--output", help="New or empty evaluation directory")
    stage9 = sub.add_parser("train-stage9", help="Run frozen reward and budget experiments")
    stage9.add_argument("--experiment-config", default=str(ROOT / "configs/stage9.yaml"))
    stage9.add_argument("--plan-dir", default=str(ROOT / "results/experiments/stage9"))
    stage9.add_argument("--runs-dir", default=str(ROOT / "results/rl/stage9"))
    stage9.add_argument("--checkpoints-dir", default=str(ROOT / "checkpoints/stage9"))
    freeze = sub.add_parser("freeze-stage9", help="Freeze the Stage 9 evaluation protocol")
    freeze.add_argument("--experiment-config", default=str(ROOT / "configs/stage9.yaml"))
    freeze.add_argument("--plan-dir", default=str(ROOT / "results/experiments/stage9"))
    freeze.add_argument("--evaluation-config", default=str(ROOT / "configs/evaluation.yaml"))
    stage9_eval = sub.add_parser("evaluate-stage9", help="Evaluate all completed Stage 9 jobs")
    stage9_eval.add_argument("--plan-dir", default=str(ROOT / "results/experiments/stage9"))
    stage9_eval.add_argument("--runs-dir", default=str(ROOT / "results/rl/stage9"))
    stage9_eval.add_argument("--checkpoints-dir", default=str(ROOT / "checkpoints/stage9"))
    stage9_eval.add_argument("--output", default=str(ROOT / "results/evaluation/stage9"))
    stage9_report = sub.add_parser("report-stage9", aliases=["report"], help="Build Stage 9 tables and figures")
    stage9_report.add_argument("--plan-dir", default=str(ROOT / "results/experiments/stage9"))
    stage9_report.add_argument("--evaluation-dir", default=str(ROOT / "results/evaluation/stage9"))
    stage9_report.add_argument("--output", default=str(ROOT / "results/reports/stage9"))
    verify = sub.add_parser("verify-stage9", help="Verify Stage 9 artifacts and predictions")
    verify.add_argument("--plan-dir", default=str(ROOT / "results/experiments/stage9"))
    verify.add_argument("--runs-dir", default=str(ROOT / "results/rl/stage9"))
    verify.add_argument("--evaluation-dir", default=str(ROOT / "results/evaluation/stage9"))
    verify.add_argument("--output", default=str(ROOT / "results/reports/stage9/verification.json"))
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    for key in ("raw_dir", "processed_dir", "samples_dir"):
        config[key] = str(ROOT / config[key])
    if args.command == "download":
        result = download(config["raw_dir"], args.archive, args.force)
    elif args.command == "inspect":
        result = inspect(config["raw_dir"])
        Path(config["processed_dir"]).mkdir(parents=True, exist_ok=True)
        write_json(Path(config["processed_dir"]) / "inspection.json", result)
    elif args.command == "preprocess":
        sizes = dict(config["sizes"])
        for split in sizes:
            override = getattr(args, f"{split}_size")
            if override is not None:
                sizes[split] = override
        result = preprocess(config, sizes, args.seed)
    elif args.command == "prepare-holdout":
        from src.data.holdout import prepare_holdout
        result = prepare_holdout(config["raw_dir"], config["samples_dir"], config["processed_dir"],
                                 args.size, args.seed)
    elif args.command in ("retrieve", "evaluate-baselines", "tune-heuristic"):
        result = stage_three(args, config)
    elif args.command in ("diagnose", "diagnose-sweep"):
        result = stage_four(args, config)
    elif args.command == "check-env":
        result = stage_five(args, config)
    elif args.command == "train-rl":
        result = stage_six(args, config)
    elif args.command == "cache-scores":
        result = cache_scores(args, config)
    elif args.command in ("train-seeds", "evaluate-rl"):
        result = stage_seven(args, config)
    elif args.command == "analyze-validation":
        from src.rl.validation_diagnostics import analyze
        bundle = graph = None
        if args.with_frontier:
            from src.rl.experiments import load_bundle
            manifest = json.loads((Path(args.run_dir) / "experiment.json").read_text(encoding="utf-8"))
            graph = manifest["graph"]
            bundle = load_bundle(ROOT, config["samples_dir"], "dev", manifest["retrieval"], graph)
            if bundle["provenance"] != manifest["provenance"]["dev"]:
                raise ValueError("Development artifacts differ from the experiment manifest")
        result = analyze(args.run_dir, config["samples_dir"], bundle, graph)
    elif args.command == "compare":
        from src.evaluation.evaluator import run_comparison
        settings = (yaml.safe_load(Path(args.evaluation_config).read_text(encoding="utf-8"))
                    if args.evaluation_config else read_config("evaluation"))
        if args.context_budget is not None:
            settings["context_token_budget"] = args.context_budget
        if args.bootstrap_samples is not None:
            settings["bootstrap_samples"] = args.bootstrap_samples
        if settings["context_token_budget"] < 1 or settings["bootstrap_samples"] < 1:
            parser.error("Context budget and bootstrap samples must be positive")
        output = args.output or ROOT / "results" / "evaluation" / f"stage8-{args.split}"
        result = run_comparison(ROOT, config["samples_dir"], args.split, args.run_dir, output,
                                read_config("baselines"), settings, args.seeds, args.checkpoint_root,
                                args.provider, args.no_generation, args.include_random, args.limit, args.sample_seed)
    elif args.command == "train-stage9":
        from src.experiments.stage9 import train_stage9
        settings = yaml.safe_load(Path(args.experiment_config).read_text(encoding="utf-8"))
        result = train_stage9(ROOT, config["samples_dir"], settings, args.plan_dir, args.runs_dir,
                              args.checkpoints_dir)
    elif args.command == "freeze-stage9":
        from src.experiments.stage9 import freeze_evaluation
        settings = yaml.safe_load(Path(args.experiment_config).read_text(encoding="utf-8"))
        evaluation = yaml.safe_load(Path(args.evaluation_config).read_text(encoding="utf-8"))
        plan = freeze_evaluation(ROOT, config["samples_dir"], settings, args.plan_dir,
                                 read_config("baselines"), evaluation)
        result = {"plan": str(Path(args.plan_dir) / "evaluation-plan.json"), "jobs": len(plan["training_plan"]["jobs"])}
    elif args.command == "evaluate-stage9":
        from src.experiments.stage9 import evaluate_stage9
        result = evaluate_stage9(ROOT, config["samples_dir"], args.plan_dir, args.runs_dir,
                                 args.checkpoints_dir, args.output)
    elif args.command in ("report-stage9", "report"):
        from src.experiments.stage9_reports import generate_report
        result = generate_report(ROOT, args.plan_dir, args.evaluation_dir, args.output, config["samples_dir"])
    elif args.command == "verify-stage9":
        from src.experiments.stage9_verify import verify_stage9
        result = verify_stage9(ROOT, config["samples_dir"], args.plan_dir, args.runs_dir,
                               args.evaluation_dir, args.output)
    else:
        result = stage_two(args, config)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
