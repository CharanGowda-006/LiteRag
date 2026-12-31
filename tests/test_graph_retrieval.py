import numpy as np
import pytest

from src.graph.construction import construct, enode, pnode
from src.graph.expansion import GraphFrontier, dynamic_threshold
from src.graph.normalization import build_aliases, normalize_entity, resolve_entity
from src.retrieval.anchors import minmax
from src.retrieval.community import community_scores


class FixtureExtractor:
    def batch(self, texts, batch_size):
        return [["ada lovelace"] if "Ada" in t else ["other"] for t in texts]


class FixtureEmbeddings:
    def paragraph_vectors(self, ids):
        return np.array([[1.0, 0.0] for _ in ids], dtype=np.float32)


def settings():
    return {"batch_size": 8, "resolution": 1.0, "seed": 42, "semantic_edges": True,
            "semantic_edge_threshold": 0.5, "semantic_neighbors": 1,
            "shared_entity_min": 2, "hub_degree": 100,
            "threshold_low": 0.1, "threshold_high": 0.5}


def test_normalization_and_aliases():
    assert normalize_entity("The New York City") == "new york city"
    aliases = build_aliases({"united states america", "united states"})
    assert resolve_entity("USA", aliases) == "united states america"
    assert "us" in aliases


def test_graph_frontier_is_scoped_and_terminates():
    rows = [{"id": "q", "question": "Ada?", "paragraphs": [
        {"id": p, "title": "Ada", "text": p} for p in ("a", "b", "outside")]}]
    graph = construct(rows, FixtureExtractor(), settings(), FixtureEmbeddings())
    assert graph.has_edge(pnode("a"), enode("ada lovelace"))
    assert community_scores(graph, "q", ["a"], 100) == [1.0]
    frontier = GraphFrontier(graph, ["a", "b"], ["a"], {"a": 1, "b": .9}, settings(), .8)
    assert frontier.expand().paragraph_id == "b"
    assert frontier.expand() is None
    assert frontier.visited == {"a", "b"}
    with pytest.raises(ValueError):
        GraphFrontier(graph, ["a"], ["outside"], {}, settings(), .5)


def test_threshold_and_normalization():
    assert dynamic_threshold(0, settings()) == pytest.approx(.1)
    assert dynamic_threshold(1, settings()) == pytest.approx(.5)
    assert np.allclose(minmax([4, 4]), [0, 0])
    assert np.allclose(minmax([2, 4]), [0, 1])
