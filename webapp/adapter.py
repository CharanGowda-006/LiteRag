"""Local, read-only adapter for LiteRag inference artifacts."""
from pathlib import Path
from functools import lru_cache
from threading import Lock
from time import perf_counter
import csv
import json
import os
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "dev", "test", "holdout")
MODES = ("dense_only", "never_expand", "always_expand", "heuristic_adaptive", "random", "ppo")
LOCK = Lock()


def config(name):
    import yaml
    return yaml.safe_load((ROOT / "configs" / (name + ".yaml")).read_text(encoding="utf-8"))


def source(split):
    if split not in SPLITS:
        raise ValueError("Unknown split")
    return ROOT / "data/processed/samples" / (split + ".inputs.jsonl")


@lru_cache(maxsize=4)
def rows(split):
    from src.data.dataset import iter_jsonl
    return {r["id"]: r for r in iter_jsonl(source(split))}


def checkpoints():
    base = ROOT / "checkpoints"
    return sorted(p.relative_to(ROOT).as_posix() for p in base.rglob("*.zip")) if base.exists() else []


def artifact_paths(split):
    return {"Processed inputs": source(split),
            "Gold annotations": source(split).with_name(split + ".labels.jsonl"),
            "Embeddings": ROOT / config("retrieval")["embedding_dir"] / (split + ".npz"),
            "Embedding metadata": ROOT / config("retrieval")["embedding_dir"] / (split + ".json"),
            "Graph": ROOT / config("graph")["graph_dir"] / (split + ".pickle"),
            "Graph metadata": ROOT / config("graph")["graph_dir"] / (split + ".json")}


def status():
    import importlib.util
    components = [{"name": "Python", "state": "READY" if sys.version_info >= (3, 11) else "NOT INITIALIZED",
                   "detail": platform.python_version()},
                  {"name": "CPU", "state": "READY", "detail": f"{os.cpu_count()} logical processors"}]
    for name in ("fastapi", "uvicorn", "numpy", "yaml", "rank_bm25", "faiss", "spacy", "sentence_transformers", "torch", "gymnasium", "stable_baselines3"):
        found = importlib.util.find_spec(name) is not None
        components.append({"name": name, "state": "READY" if found else "MISSING", "detail": "Python package"})
    for split in ("train", "dev", "test"):
        raw = ROOT / "data/raw" / f"musique_ans_v1.0_{split}.jsonl"
        components.append({"name": f"Raw {split}", "state": "READY" if raw.is_file() else "MISSING",
                           "detail": raw.relative_to(ROOT).as_posix()})
    splits = []
    for split in SPLITS:
        paths = artifact_paths(split)
        if os.name == "nt":
            paths["Semantic score cache"] = paths["Embeddings"].with_suffix(".scores.npz")
            paths["Score cache metadata"] = paths["Embeddings"].with_suffix(".scores.json")
        items = [{"name": name, "state": "READY" if path.is_file() else "MISSING",
                  "detail": path.relative_to(ROOT).as_posix()} for name, path in paths.items()]
        ready = all(i["state"] == "READY" for i in items if i["name"] != "Gold annotations")
        splits.append({"id": split, "ready": ready, "items": items})
    cps = checkpoints()
    report = ROOT / "results/reports/stage9/comparison-by-hop.csv"
    components.extend([
        {"name": "PPO checkpoints", "state": "READY" if cps else "MISSING", "detail": f"{len(cps)} archive(s) found"},
        {"name": "Experiment report", "state": "READY" if report.exists() else "MISSING",
         "detail": "results/reports/stage9/comparison-by-hop.csv"}])
    return {"components": components, "splits": splits, "checkpoints": cps,
            "note": "READY indicates file/package presence. Integrity is checked when loading."}


@lru_cache(maxsize=2)
def bundle(split):
    from src.retrieval.embeddings import EmbeddingStore
    from src.graph.construction import load_graph, graph_cache_matches
    paths = artifact_paths(split)
    for name, path in paths.items():
        if name != "Gold annotations" and not path.is_file():
            raise FileNotFoundError(f"{name} missing: {path.relative_to(ROOT)}. Follow the setup guide.")
    ret, graph_cfg, rl, base = (config(n) for n in ("retrieval", "graph", "rl", "baselines"))
    meta = json.loads(paths["Graph metadata"].read_text(encoding="utf-8"))
    expected = dict(meta, config=graph_cfg)
    if not graph_cache_matches(meta, expected):
        raise ValueError("Graph configuration differs from the saved graph. Rebuild in a fresh workspace.")
    if graph_cfg.get("semantic_edges"):
        from src.data.download import sha256
        if meta.get("embedding_sha256") != sha256(paths["Embeddings"]):
            raise ValueError("Graph embedding hash differs from the current embedding file.")
    score_path = paths["Embeddings"].with_suffix(".scores.npz")
    if os.name == "nt" and not (score_path.is_file() and score_path.with_suffix(".json").is_file()):
        raise FileNotFoundError("Windows inference requires the score cache. Run python main.py cache-scores --split " + split)
    embeddings = EmbeddingStore(paths["Embeddings"], source(split), ret,
                                score_cache=score_path if score_path.is_file() else None)
    graph = load_graph(paths["Graph"], source(split))
    return rows(split), embeddings, graph, ret, graph_cfg, rl, base


@lru_cache(maxsize=3)
def policy(relative):
    if relative not in checkpoints():
        raise FileNotFoundError("Select an existing trusted PPO checkpoint in System Status.")
    from src.rl.policy import load_policy
    return load_policy(ROOT / relative)


def run(split, qid, mode, checkpoint=None):
    if mode not in MODES:
        raise ValueError("Unknown strategy")
    # Serialize shared model inference and cache initialization on CPU.
    with LOCK:
        data, emb, graph, ret, gc, rl, base = bundle(split)
        if qid not in data:
            raise KeyError("Question not found in selected split")
        row = data[qid]
        from src.retrieval.anchors import score_candidates
        from src.retrieval.baselines import retrieve
        from src.graph.expansion import GraphFrontier
        ids = [p["id"] for p in row["paragraphs"]]
        ranked = score_candidates(row, emb, graph, ret, gc)
        if mode == "ppo":
            if not checkpoint:
                raise FileNotFoundError("PPO requires a trusted trained checkpoint. Add one under checkpoints/ and select it.")
            from src.rl.environment import GraphRetrievalEnv
            model = policy(checkpoint)
            env = GraphRetrievalEnv([row], emb, graph, ret, gc, dict(rl, episode_cache_size=0))
            start = perf_counter()
            obs, info = env.reset(options={"question_id": qid})
            actions = []
            while True:
                frontier = frontier_items(env.frontier)
                action, _ = model.predict(obs, deterministic=True)
                action = int(action.item()) if hasattr(action, "item") else int(action)
                before = set(info["evidence_ids"])
                obs, _, done, truncated, info = env.step(action)
                added = list(set(info["evidence_ids"]) - before)
                parent = next((f["parent"] for f in frontier if added and f["paragraph_id"] == added[0]), None)
                actions.append({"action": "EXPAND" if action == 1 else "STOP",
                                "parent": parent, "paragraph_id": added[0] if added else None,
                                "reason": info["termination_reason"], "frontier": frontier,
                                "remaining": max(0, env.budget - info["expansions"])})
                if done or truncated:
                    break
            result = {"initial_ids": info["initial_ids"], "evidence_ids": info["evidence_ids"],
                      "expansions": info["expansions"], "actions": actions,
                      "retrieval_seconds": perf_counter() - start,
                      "graph_seconds": env.frontier.traversal_seconds,
                      "edges_examined": info["edges_examined"]}
        else:
            result = retrieve(row, emb, graph, ret, gc, base, mode)
            # Reconstruct frontier snapshots using the same graph frontier and actual decisions.
            # This diagnostic replay is excluded from the measured retrieval time.
            if mode not in ("dense_only", "never_expand"):
                sem = {r["paragraph_id"]: r["semantic"] for r in ranked}
                initial = result["initial_ids"]
                f = GraphFrontier(graph, ids, initial, sem, gc, max((sem[p] for p in initial), default=0))
                for i, a in enumerate(result["actions"]):
                    a["frontier"] = frontier_items(f)
                    a["remaining"] = max(0, base["max_expansions"] - i)
                    if a["action"] == "EXPAND":
                        f.expand()
        if mode == "dense_only":
            scores = dict(zip(ids, map(float, emb.scores(qid, ids))))
            ranked = [{"paragraph_id": pid, "semantic": scores[pid]} for pid in sorted(ids, key=lambda p: (-scores[p], p))]
        paragraphs = {p["id"]: p for p in row["paragraphs"]}
        labels = {}
        label_path = artifact_paths(split)["Gold annotations"]
        if label_path.exists():
            from src.data.dataset import iter_jsonl
            labels = next((r for r in iter_jsonl(label_path) if r["id"] == qid), {})
        gold = labels.get("supporting_ids") if labels.get("has_gold") else None
        metrics = None
        if gold:
            from src.evaluation.metrics import evidence_scores
            metrics = evidence_scores(result["evidence_ids"], gold, ret["top_k"])
            metrics["objective"] = metrics["f1"] - 0.02 * result["expansions"]
        from src.retrieval.baselines import token_count
        tokens = sum(token_count(paragraphs[p]["title"] + " " + paragraphs[p]["text"])
                     for p in result["evidence_ids"])
        nodes, edges = graph_slice(graph, row["paragraphs"])
        return {"question": row["question"], "question_id": qid, "split": split, "mode": mode,
                "checkpoint": checkpoint if mode == "ppo" else None, "budget": base["max_expansions"] if mode != "ppo" else rl["max_expansions"],
                "anchors": result["initial_ids"], "evidence": [paragraphs[p] for p in result["evidence_ids"]],
                "ranking": ranked, "actions": result["actions"], "expansions": result["expansions"],
                "seconds": result["retrieval_seconds"], "retrieved_tokens": tokens,
                "graph_seconds": result.get("graph_seconds"),
                "edges_examined": result.get("edges_examined"), "metrics": metrics,
                "supporting_ids": gold, "graph": {"nodes": nodes, "edges": edges}}


def frontier_items(frontier):
    from dataclasses import asdict
    return [asdict(x) for x in sorted(frontier.items.values(), key=lambda x: (-x.score, x.depth, x.paragraph_id))]


def graph_slice(graph, paragraphs):
    """Actual question paragraphs and their entity neighbors, bounded to the question."""
    from src.graph.construction import pnode
    titles = {pnode(p["id"]): p["title"] for p in paragraphs}
    ps = {p for p in titles if p in graph}
    selected = ps | {n for p in ps for n in graph.neighbors(p) if graph.nodes[n].get("kind") == "entity"}
    nodes = [{"id": n, "kind": graph.nodes[n]["kind"],
              "label": titles.get(n, n[2:]), "community": graph.nodes[n].get("community")} for n in sorted(selected)]
    edges = [{"source": a, "target": b, "relations": graph[a][b].get("relations", {})}
             for a, b in graph.subgraph(selected).edges()]
    return nodes, edges


def report():
    path = ROOT / "results/reports/stage9/comparison-by-hop.csv"
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as f:
            data = [r for r in csv.DictReader(f) if r.get("hop_count") == "all"]
        if data:
            for row in data:
                if row.get("retrieval_seconds") not in (None, ""):
                    row["latency"] = float(row["retrieval_seconds"]) * 1000
            expected = {"ppo": {"f1": .5327, "recall": .6272, "expansions": .3340, "objective": .5260},
                        "never_expand": {"f1": .5103, "objective": .5103},
                        "always_expand": {"recall": .7848, "expansions": 2.7400}}
            discrepancies = []
            for row in data:
                for key, reference in expected.get(row.get("method"), {}).items():
                    try:
                        value = float(row[key])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if abs(value - reference) > .0002:
                        discrepancies.append(f'{row["method"]} {key}: {value} vs README {reference}')
            return {"source": "Stage 9 comparison-by-hop.csv", "rows": data,
                    "discrepancies": discrepancies}
    return {"source": "README.md · recorded holdout summary", "rows": [
        {"method": "ppo", "f1": 0.5327, "recall": 0.6272, "expansions": 0.3340, "objective": 0.5260},
        {"method": "never_expand", "f1": 0.5103, "expansions": 0, "objective": 0.5103},
        {"method": "always_expand", "recall": 0.7848, "expansions": 2.7400}]}
