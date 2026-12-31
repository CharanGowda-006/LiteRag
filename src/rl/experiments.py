"""Reproducible multi-seed training and dev-only checkpoint validation."""
from copy import deepcopy
import csv
import json
from pathlib import Path
import statistics
from time import time

from src.data.dataset import iter_jsonl
from src.data.download import sha256
from src.graph.construction import load_graph
from src.project_paths import resolve_checkpoint
from src.retrieval.embeddings import EmbeddingStore, input_path
from src.retrieval.score_cache import ensure_score_cache
from .environment import GraphRetrievalEnv
from .evaluate_policy import evaluate_policy, write_traces
from .reward import EvidenceReward


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_bundle(root, samples, split, retrieval, graph_config):
    if split not in ("train", "dev"):
        raise ValueError("Training and validation bundles are restricted to train and dev")
    root, samples = Path(root), Path(samples)
    source, label_path = input_path(samples, split), samples / f"{split}.labels.jsonl"
    embedding_path = root / retrieval["embedding_dir"] / f"{split}.npz"
    graph_path = root / graph_config["graph_dir"] / f"{split}.pickle"
    scores = ensure_score_cache(source, embedding_path)
    embeddings = EmbeddingStore(embedding_path, source, retrieval, score_cache=scores)
    graph = load_graph(graph_path, source)
    rows = list(iter_jsonl(source))
    labels = {}
    for item in iter_jsonl(label_path):
        if not item.get("has_gold") or not item.get("supporting_ids"):
            raise ValueError(f"Missing {split} support labels for {item['id']}")
        labels[item["id"]] = {"supporting_ids": set(item["supporting_ids"]),
                              "hop_count": item["hop_count"]}
    for row in rows:
        if row["id"] not in labels or not labels[row["id"]]["supporting_ids"] <= {
                p["id"] for p in row["paragraphs"]}:
            raise ValueError(f"Invalid {split} support labels: {row['id']}")
    provenance = {"questions": len(rows), "inputs_sha256": sha256(source),
                  "labels_sha256": sha256(label_path), "graph_sha256": sha256(graph_path),
                  "embeddings_sha256": sha256(embedding_path), "scores_sha256": sha256(scores)}
    return {"rows": rows, "labels": labels, "embeddings": embeddings,
            "graph": graph, "provenance": provenance}


def validation_bundle(bundle, retrieval, graph_config, config):
    gold = {qid: r["supporting_ids"] for qid, r in bundle["labels"].items()}
    reward = EvidenceReward(gold, config["reward"], config["ppo"]["gamma"])
    env = GraphRetrievalEnv(bundle["rows"], bundle["embeddings"], bundle["graph"],
                            retrieval, graph_config, config, reward)
    return {"env": env, "labels": bundle["labels"], "config": config["validation"]}


def aggregate_seeds(rows):
    metrics = ("objective", "f1", "precision", "recall", "expansions", "retrieved_tokens",
               "edges_examined", "return", "expand_frequency", "stop_frequency")
    result = {}
    for phase in ("best", "final"):
        selected = [r for r in rows if r["selection"] == phase]
        result[phase] = {}
        for metric in metrics:
            values = [r[metric] for r in selected]
            result[phase][metric] = {"mean": statistics.mean(values),
                                     "std": statistics.stdev(values) if len(values) > 1 else 0.}
    return result


def plot_runs(output, seeds):
    import os
    import tempfile
    output = Path(output)
    with tempfile.TemporaryDirectory(prefix="graph-rl-mpl-") as cache:
        previous = os.environ.get("MPLCONFIGDIR")
        if previous is None:
            os.environ["MPLCONFIGDIR"] = cache
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
            for seed in seeds:
                directory = output / f"seed-{seed}"
                with (directory / "episodes.jsonl").open(encoding="utf-8") as stream:
                    episodes = [json.loads(line) for line in stream]
                window = 50
                returns, xs, ys = [], [], []
                for ep in episodes:
                    returns.append(ep["return"])
                    xs.append(ep["step"])
                    ys.append(sum(returns[-window:]) / min(window, len(returns)))
                axes[0].plot(xs, ys, label=str(seed))
                with (directory / "validation.jsonl").open(encoding="utf-8") as stream:
                    validations = [json.loads(line) for line in stream]
                steps = [r["step"] for r in validations]
                axes[1].plot(steps, [r["overall"]["f1"] for r in validations], marker="o", label=str(seed))
                axes[2].plot(steps, [r["overall"]["expansions"] for r in validations], marker="o", label=str(seed))
            for ax, title, ylabel in zip(axes, ("Training return", "Dev evidence F1", "Dev expansions"),
                                          ("50-episode mean", "F1", "Expansions per question")):
                ax.set_title(title)
                ax.set_xlabel("Training steps")
                ax.set_ylabel(ylabel)
                ax.grid(alpha=.25)
                ax.legend(title="Seed")
            fig.savefig(output / "training-validation.png", dpi=150)
            plt.close(fig)
        finally:
            if previous is None:
                os.environ.pop("MPLCONFIGDIR", None)


def train_seeds(root, samples, retrieval, graph_config, config, seeds, output, checkpoints):
    from .train import train_ppo
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
        raise ValueError("Seeds must be unique nonnegative integers")
    output, checkpoints = Path(output), Path(checkpoints)
    for path in (output, checkpoints):
        if path.exists() and any(path.iterdir()):
            raise FileExistsError(f"Experiment directory is not empty: {path}")
    train = load_bundle(root, samples, "train", retrieval, graph_config)
    dev = load_bundle(root, samples, "dev", retrieval, graph_config)
    output.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version": 1, "status": "running", "created_unix": time(), "seeds": seeds,
                "rl_config": config, "retrieval": retrieval, "graph": graph_config,
                "provenance": {"train": train["provenance"], "dev": dev["provenance"]},
                "selection": "Maximum dev F1 minus expansion_cost times mean expansions"}
    write_json(output / "experiment.json", manifest)
    rows = []
    try:
        for seed in seeds:
            cfg = deepcopy(config)
            cfg["seed"] = seed
            validation = validation_bundle(dev, retrieval, graph_config, cfg)
            provenance = {"train": train["provenance"], "dev": dev["provenance"]}
            result = train_ppo(train["rows"], train["embeddings"], train["graph"], retrieval,
                               graph_config, cfg, {q: x["supporting_ids"] for q, x in train["labels"].items()},
                               seed, output / f"seed-{seed}", checkpoints / f"seed-{seed}",
                               provenance, validation)
            for selection in ("best", "final"):
                report = result["validation"][selection]
                rows.append({"seed": seed, "selection": selection, "step": report["step"],
                             **report["overall"]})
            write_json(output / "partial-seeds.json", rows)
        fields = list(rows[0])
        with (output / "validation-summary.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        summary = {"seeds": seeds, "per_seed": rows, "aggregate": aggregate_seeds(rows)}
        write_json(output / "validation-summary.json", summary)
        plot_runs(output, seeds)
        from .validation_diagnostics import analyze
        analyze(output, samples, dev, graph_config)
        manifest["status"] = "completed"
        write_json(output / "experiment.json", manifest)
        return summary
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        write_json(output / "experiment.json", manifest)
        raise


def revalidate(root, samples, run_dir, checkpoint, output, config_override=None):
    from .policy import load_policy
    run_dir, output = Path(run_dir), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Validation directory is not empty: {output}")
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    config, retrieval, graph = manifest["rl_config"], manifest["retrieval"], manifest["graph"]
    if config_override is not None:
        config["validation"] = dict(config["validation"], **config_override)
    bundle = load_bundle(root, samples, "dev", retrieval, graph)
    expected = manifest.get("provenance", {}).get("dev")
    if expected and expected != bundle["provenance"]:
        raise ValueError("Development artifacts differ from the training manifest")
    validation = validation_bundle(bundle, retrieval, graph, config)
    checkpoint = (Path(checkpoint) if checkpoint else
                  resolve_checkpoint(root, manifest["checkpoint_directory"]) / "best_policy.zip")
    import torch
    torch.set_num_threads(int(config["ppo"]["torch_threads"]))
    model = load_policy(checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    report, records = evaluate_policy(model, validation["env"], validation["labels"],
                                      validation["config"], return_records=True)
    write_traces(output / "traces.jsonl", records)
    write_json(output / "validation.json", {"checkpoint": str(checkpoint), "dev": bundle["provenance"],
                                           "config": validation["config"], **report})
    validation["env"].close()
    return report
