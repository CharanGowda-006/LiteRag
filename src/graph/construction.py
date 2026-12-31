"""Construct a reusable graph from one split's inference inputs only."""
import itertools
import json
import pickle
from pathlib import Path
from collections import Counter

import networkx as nx
import numpy as np

from src.data.dataset import iter_jsonl
from src.data.download import sha256
from .entity_extraction import EntityExtractor
from .normalization import build_aliases, resolve_entity


def pnode(pid):
    return "p:" + pid


def enode(name):
    return "e:" + name


def add_relation(graph, a, b, relation, weight=1.0):
    if a == b:
        return
    if graph.has_edge(a, b):
        edge = graph[a][b]
        edge["relations"][relation] = edge["relations"].get(relation, 0.0) + weight
    else:
        graph.add_edge(a, b, relations={relation: weight})


def construct(rows, extractor, config, embeddings=None):
    paragraphs = {}
    for row in rows:
        for p in row["paragraphs"]:
            paragraphs[p["id"]] = p["title"] + "\n" + p["text"]
    pids = list(paragraphs)
    raw = extractor.batch(list(paragraphs.values()), config["batch_size"])
    aliases = build_aliases({entity for entities in raw for entity in entities})
    entities = {pid: sorted({resolve_entity(e, aliases) for e in names})
                for pid, names in zip(pids, raw)}
    graph = nx.Graph()
    cooccurrence = Counter()
    for pid, names in entities.items():
        graph.add_node(pnode(pid), kind="paragraph", entities=names)
        for name in names:
            graph.add_node(enode(name), kind="entity")
            add_relation(graph, pnode(pid), enode(name), "membership")
        cooccurrence.update(itertools.combinations(names, 2))
    entity_graph = nx.Graph()
    entity_graph.add_nodes_from(enode(e) for names in entities.values() for e in names)
    for (a, b), count in cooccurrence.items():
        add_relation(graph, enode(a), enode(b), "cooccurrence", float(count))
        entity_graph.add_edge(enode(a), enode(b), weight=float(count))
    if entity_graph.number_of_edges():
        communities = nx.community.louvain_communities(
            entity_graph, weight="weight", resolution=config["resolution"], seed=config["seed"])
    else:
        communities = [{n} for n in entity_graph]
    communities.sort(key=lambda c: min(c))
    for cid, members in enumerate(communities):
        for node in members:
            graph.nodes[node]["community"] = cid
    for name in entity_graph:
        graph.nodes[name]["paragraph_degree"] = sum(
            graph.nodes[n]["kind"] == "paragraph" for n in graph.neighbors(name))
    for pid, names in entities.items():
        graph.nodes[pnode(pid)]["communities"] = sorted({
            graph.nodes[enode(e)]["community"] for e in names})
    # Paragraph-pair relations are restricted to pairs co-occurring in a question.
    seen_pairs = set()
    query_entities = extractor.batch([r["question"] for r in rows], config["batch_size"])
    graph.graph["query_entities"] = {
        r["id"]: sorted({resolve_entity(e, aliases) for e in names})
        for r, names in zip(rows, query_entities)}
    for row in rows:
        ids = [p["id"] for p in row["paragraphs"]]
        for a, b in itertools.combinations(ids, 2):
            pair = tuple(sorted((a, b)))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            shared = len(set(entities[a]) & set(entities[b]))
            if shared >= config["shared_entity_min"]:
                add_relation(graph, pnode(a), pnode(b), "shared_entity", float(shared))
        if config["semantic_edges"]:
            if embeddings is None:
                raise ValueError("Semantic edges require cached embeddings")
            vectors = embeddings.paragraph_vectors(ids)
            similarities = vectors @ vectors.T
            for i, a in enumerate(ids):
                ranked = sorted((j for j in range(len(ids)) if j != i),
                                key=lambda j: (-float(similarities[i, j]), ids[j]))
                for j in ranked[:config["semantic_neighbors"]]:
                    b, score = ids[j], float(similarities[i, j])
                    if score >= config["semantic_edge_threshold"]:
                        u, v = pnode(a), pnode(b)
                        # A pair can occur in several questions. Keep its cosine once.
                        if not graph.has_edge(u, v) or "semantic" not in graph[u][v]["relations"]:
                            add_relation(graph, u, v, "semantic", score)
    graph.graph["aliases"] = aliases
    return graph


def build_graph(samples_dir, split, config, embedding_dir, retrieval_config, force=False):
    source = Path(samples_dir) / f"{split}.inputs.jsonl"
    directory = Path(config["graph_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{split}.pickle"
    meta_path = directory / f"{split}.json"
    signature = {"schema": 1, "source_sha256": sha256(source), "config": config}
    embeddings = None
    if config["semantic_edges"]:
        from src.retrieval.embeddings import EmbeddingStore
        ep = Path(embedding_dir) / f"{split}.npz"
        embeddings = EmbeddingStore(ep, source, retrieval_config)
        signature["embedding_sha256"] = sha256(ep)
    if not force and target.exists() and meta_path.exists():
        previous = json.loads(meta_path.read_text(encoding="utf-8"))
        if graph_cache_matches(previous, signature):
            return target
    extractor = EntityExtractor(config["spacy_model"], config["entity_labels"])
    graph = construct(list(iter_jsonl(source)), extractor, config, embeddings)
    temp = target.with_suffix(".tmp")
    with temp.open("wb") as stream:
        pickle.dump(graph, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temp.replace(target)
    meta_path.write_text(json.dumps(signature, indent=2), encoding="utf-8")
    return target


def graph_cache_matches(previous, current):
    """Runtime frontier settings do not change the offline graph."""
    runtime = {"graph_dir", "hub_degree", "max_depth", "threshold_low", "threshold_high", "threshold_grid"}
    def construction_signature(signature):
        result = dict(signature)
        result["config"] = {k: v for k, v in signature["config"].items() if k not in runtime}
        return result
    return construction_signature(previous) == construction_signature(current)


def load_graph(path, source=None):
    """Load only trusted, locally generated graph artifacts."""
    path = Path(path)
    if source:
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if meta["source_sha256"] != sha256(source):
            raise ValueError(f"Stale graph: {path}")
    with path.open("rb") as stream:
        return pickle.load(stream)
