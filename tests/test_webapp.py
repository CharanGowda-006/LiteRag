"""Web adapter tests use explicitly synthetic fixtures, never production data."""
import time
from types import SimpleNamespace

import networkx as nx
import pytest
from fastapi.testclient import TestClient

from webapp import adapter
from webapp.app import app


@pytest.fixture
def client():
    return TestClient(app)


def test_status_report_and_missing_dataset(client):
    assert client.get("/").status_code == 200
    assert client.get("/api/status").json()["components"]
    assert client.get("/api/report").json()["rows"]
    assert client.get("/api/questions/unknown").status_code == 404
    assert client.post("/api/runs", json={"split": "dev", "question_id": "q",
                                         "mode": "unknown"}).status_code == 400
    assert client.post("/api/runs", json={"split": "dev", "question_id": "q",
                                         "mode": "ppo"}).status_code == 409
    assert client.get("/api/runs/not-found").status_code == 404


def test_real_retrieval_functions_with_synthetic_fixture(client, monkeypatch, tmp_path):
    row = {"id": "q", "question": "Where was Ada born?", "paragraphs": [
        {"id": "a", "title": "Ada", "text": "Ada was born in London.", "original_indices": [0]},
        {"id": "b", "title": "London", "text": "London is in England.", "original_indices": [1]},
        {"id": "c", "title": "River", "text": "A river flows north.", "original_indices": [2]}]}
    g = nx.Graph()
    for p in row["paragraphs"]:
        g.add_node("p:" + p["id"], kind="paragraph", entities=[], communities=[])
    g.add_edge("p:a", "p:b", relations={"semantic": .9})
    g.graph["query_entities"] = {"q": []}
    emb = SimpleNamespace(scores=lambda q, ids: [.9 if p == "a" else .8 if p == "b" else .1 for p in ids])
    ret, gc, rl, base = (adapter.config(n) for n in ("retrieval", "graph", "rl", "baselines"))
    ret = dict(ret, top_k=1)
    source = tmp_path / "dev.inputs.jsonl"
    source.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(adapter, "source", lambda split: source)
    monkeypatch.setattr(adapter, "rows", lambda split: {"q": row})
    monkeypatch.setattr(adapter, "bundle", lambda split: ({"q": row}, emb, g, ret, gc, rl, base))
    monkeypatch.setattr(adapter, "artifact_paths", lambda split: {"Gold annotations": tmp_path / "missing"})
    assert client.get("/api/questions/dev").json()["questions"][0]["id"] == "q"
    for mode in ("dense_only", "never_expand", "always_expand", "heuristic_adaptive", "random"):
        response = client.post("/api/runs", json={"split": "dev", "question_id": "q", "mode": mode})
        assert response.status_code == 202
        job = response.json()["id"]
        for _ in range(100):
            state = client.get("/api/runs/" + job).json()
            if state["state"] in ("complete", "error"):
                break
            time.sleep(.02)
        assert state["state"] == "complete", state
        result = state["result"]
        assert result["anchors"] == ["a"]
        assert result["metrics"] is None
        assert result["graph"]["edges"]
        if mode == "always_expand":
            assert result["expansions"] == 1
            assert result["actions"][0]["paragraph_id"] == "b"
            assert result["actions"][0]["frontier"][0]["paragraph_id"] == "b"
