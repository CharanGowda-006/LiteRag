import networkx as nx
import numpy as np
import pytest
import json

from src.evaluation import diagnostic_reports
from src.evaluation.diagnostic_reports import summarize
from src.evaluation.diagnostics import (analyze_question, bounded_oracle,
                                        candidate_adjacency, distances)


class Scores:
    def scores(self, qid, ids):
        return np.array([{"a": .9, "b": .8, "c": .2, "d": .7, "e": .6}[p] for p in ids])


def test_connectivity_funnel_and_depth():
    g = nx.Graph()
    for p in "abcde":
        g.add_node("p:" + p, kind="paragraph", entities=[])
    for name, degree, members in (("hub", 99, "ab"), ("rare", 2, "ac")):
        g.add_node("e:" + name, kind="entity", paragraph_degree=degree)
        for p in members:
            g.nodes["p:" + p]["entities"].append(name)
            g.add_edge("p:" + p, "e:" + name, relations={"membership": 1})
    for a, b in ("ad", "de"):
        g.add_edge("p:" + a, "p:" + b, relations={"semantic": .9})
    raw, filtered = candidate_adjacency(g, list("abcde"), 10)
    assert set(distances(raw, ["a"])) == set("abcde")
    assert set(distances(filtered, ["a"])) == set("acde")
    row = {"id": "q", "paragraphs": [{"id": p} for p in "abcde"]}
    cfg = {"hub_degree": 10, "threshold_low": .5, "threshold_high": .5, "max_depth": 1}
    result = analyze_question(row, g, Scores(), {"top_k": 1}, cfg, set("bce"), "dense", 4)
    m = result["metrics"]
    assert m["disconnected_missing"] == 0
    assert m["hub_blocked_missing"] == 1
    assert m["semantic_blocked_missing"] == 1
    assert m["depth_blocked_missing"] == 1
    assert m["actual_recovered"] == 0


def test_oracle_bridges_and_truncation():
    adjacency = {"a": {"b"}, "b": {"a", "c"}, "c": {"b"}}
    assert bounded_oracle(adjacency, ["a"], set("abc"), {"c"}, 1, 3)["recovered"] == 0
    result = bounded_oracle(adjacency, ["a"], set("abc"), {"c"}, 2, 3)
    assert result["recovered"] == 1 and result["exact"]
    limited = bounded_oracle(adjacency, ["a"], set("abc"), {"c"}, 2, 3, state_limit=1)
    assert not limited["exact"]


def test_summary_denominators():
    metrics = {"missing_count": 2, "raw_reachable_missing": 1, "hub_reachable_missing": 1,
               "semantic_reachable_missing": 1, "depth_reachable_missing": 1,
               "actual_recovered": 1, "actual_expansions": 2, "recovered_all_missing": 0}
    summary = summarize([{"metrics": metrics}])
    assert summary["raw_reachable_fraction"] == .5
    assert summary["expansion_precision_micro"] == .5
    assert summary["conditional_full_recovery"] == 0
    flat = [{"question_id": "q", "anchor_mode": "dense", "hop_count": 2, **metrics}]
    assert summarize(flat) == summary


def test_diagnostic_report_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostic_reports, "plot_summary", lambda *args: None)
    graph = nx.Graph()
    for p in "abcde":
        graph.add_node("p:" + p, kind="paragraph", entities=[])
    graph.add_edge("p:a", "p:b", relations={"semantic": .9})
    row = {"id": "q", "paragraphs": [{"id": p} for p in "abcde"]}
    label = {"id": "q", "has_gold": True, "supporting_ids": ["b"], "hop_count": 2}
    (tmp_path / "dev.inputs.jsonl").write_text(json.dumps(row) + "\n", encoding="utf8")
    (tmp_path / "dev.labels.jsonl").write_text(json.dumps(label) + "\n", encoding="utf8")
    config = {"hub_degree": 10, "threshold_low": .5, "threshold_high": .5, "max_depth": 2}
    out = tmp_path / "out"
    report = diagnostic_reports.run_diagnostics(tmp_path, "dev", Scores(), graph, {"top_k": 1},
                                                config, 2, out, modes=("dense",))
    assert report["summary"][0]["actual_recovered"] == 1
    assert (out / "summary.csv").exists() and (out / "questions.csv").exists()
    with pytest.raises(ValueError, match="restricted"):
        diagnostic_reports.run_diagnostics(tmp_path, "test", Scores(), graph, {"top_k": 1},
                                           config, 2, out)
