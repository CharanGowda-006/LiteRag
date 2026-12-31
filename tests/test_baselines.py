import networkx as nx
import numpy as np
import pytest

from src.evaluation.baseline_validation import evidence_metrics
from src.retrieval.baselines import retrieve


class Scores:
    def scores(self, qid, ids):
        return np.array([{"a": .9, "b": .8, "c": .7}[p] for p in ids])


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr("src.retrieval.anchors.bm25_scores",
                        lambda question, paragraphs, **kw: np.zeros(len(paragraphs)))
    graph = nx.Graph()
    graph.graph["query_entities"] = {"q": []}
    for p in ("a", "b", "c", "outside"):
        graph.add_node("p:" + p, kind="paragraph", entities=[], communities=[])
    for a, b in (("a", "b"), ("b", "c"), ("a", "outside")):
        graph.add_edge("p:" + a, "p:" + b, relations={"semantic": .9})
    row = {"id": "q", "question": "alpha beta", "paragraphs": [
        {"id": p, "title": p, "text": p, "original_indices": [i]}
        for i, p in enumerate(("a", "b", "c"))]}
    retrieval = {"top_k": 1, "weights": {"semantic": 1, "lexical": 0, "community": 0}, "bm25": {}}
    graph_config = {"threshold_low": .1, "threshold_high": .1, "hub_degree": 100, "max_depth": 3}
    settings = {"max_expansions": 4, "seed": 42, "random_expand_probability": 0,
                "heuristic": {"confidence_top_m": 3, "semantic_weight": .5,
                              "sufficient_confidence": .95, "min_frontier_score": .1}}
    return row, Scores(), graph, retrieval, graph_config, settings


def test_fixed_and_adaptive_modes(setup):
    dense = retrieve(*setup, "dense_only")
    never = retrieve(*setup, "never_expand")
    always = retrieve(*setup, "always_expand")
    heuristic = retrieve(*setup, "heuristic_adaptive")
    assert dense["evidence_ids"] == never["evidence_ids"] == ["a"]
    assert always["evidence_ids"] == ["a", "b", "c"]
    assert heuristic["evidence_ids"] == ["a", "b", "c"]
    assert always["expansions"] == 2
    assert always["actions"][-1]["reason"] == "empty_frontier"
    assert "outside" not in always["evidence_ids"]


def test_budget_heuristic_and_random_stop(setup):
    setup[-1]["max_expansions"] = 1
    assert retrieve(*setup, "always_expand")["evidence_ids"] == ["a", "b"]
    setup[-1]["heuristic"]["sufficient_confidence"] = 0
    assert retrieve(*setup, "heuristic_adaptive")["actions"][-1]["reason"] == "sufficient_context"
    assert retrieve(*setup, "random")["actions"][-1]["reason"] == "random_stop"


def test_metrics_and_no_gold_in_policy(setup):
    result = retrieve(*setup, "always_expand")
    metrics = evidence_metrics(result, {"a", "c"}, 1, setup[0], ["c"])
    assert metrics["precision_at_k"] == 1
    assert metrics["recall_at_k"] == .5
    assert metrics["recovered_missing"] == 1
    setup[0]["is_supporting"] = ["outside"]
    assert retrieve(*setup, "always_expand")["evidence_ids"] == result["evidence_ids"]
