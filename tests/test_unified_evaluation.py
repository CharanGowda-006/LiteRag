import json
from types import SimpleNamespace

import networkx as nx
import pytest

from src.evaluation.evaluator import aggregate, baseline_actions, replay_reward, score_question
from src.evaluation.metrics import (action_scores, answer_in_context, answer_scores,
                                    evidence_scores, recovery_scores)
from src.evaluation.statistics import paired_bootstrap
from src.generation.answer_generator import AnswerGenerator
from src.generation.context_builder import build_context
from src.rl.reward import EvidenceReward


def test_evidence_rank_metrics_and_missing():
    m = evidence_scores(["x", "a", "a", "b"], {"a", "b", "c"}, 2)
    assert m["precision_at_k"] == .5
    assert m["recall_at_k"] == pytest.approx(1 / 3)
    assert m["f1_at_k"] == pytest.approx(2 / 5)
    assert m["mrr_at_k"] == .5
    assert 0 < m["ndcg_at_k"] < 1
    assert m["f1"] == pytest.approx(4 / 6)
    with pytest.raises(ValueError):
        evidence_scores([], set(), 1)
    assert recovery_scores(["x"], ["x", "a"], {"a", "b"})["recovered_all"] == 0
    assert recovery_scores(["x"], ["x", "a"], {"a", "b"})["recovered_any"] == 1
    assert recovery_scores(["a"], ["a"], {"a"})["missing_fraction_recovered"] is None


def test_answer_metrics_and_context_boundaries():
    assert answer_scores("The New York!", ["NYC", "New York"]) == {"answer_em": 1., "answer_f1": 1.}
    assert answer_scores("red fox", ["red bird"])["answer_f1"] == .5
    assert answer_scores("x", [])["answer_em"] is None
    assert answer_in_context("Yorkshire", ["York"]) == 0
    assert answer_in_context("In New York City", ["New York"]) == 1
    assert answer_in_context("anything", []) is None


def test_context_budget_and_source_relationships():
    graph = nx.Graph()
    for pid in ("a", "b"):
        graph.add_node("p:" + pid, entities=["ada"])
    graph.add_node("e:ada", paragraph_degree=2)
    row = {"paragraphs": [{"id": p, "title": p, "text": "Ada wrote books " * 8}
                          for p in ("a", "b")]}
    ctx = build_context(row, ["b", "a", "a"], graph, {"a": .9, "b": .8}, 150, .2)
    assert ctx.paragraph_ids == ["a", "b"]
    assert ctx.relationships == [{"paragraph_ids": ["a", "b"], "entity": "ada"}]
    assert ctx.token_count <= 150
    short = build_context(row, ["a", "b"], graph, {"a": .9, "b": .8}, 12, .2)
    assert short.token_count <= 12 and short.truncated
    with pytest.raises(ValueError):
        build_context(row, ["other"], graph, {}, 12)


def test_extractive_cache_and_prompt(tmp_path):
    gen = AnswerGenerator("extractive", {}, tmp_path)
    first = gen.generate("When was it built?", "It was built in 1998.")
    second = gen.generate("When was it built?", "It was built in 1998.")
    assert first["answer"] == "1998" and not first["cache_hit"]
    assert second["cache_hit"] and second["actual_api_cost"] == 0
    assert len(list(tmp_path.glob("*.json"))) == 1
    assert json.loads(next(tmp_path.glob("*.json")).read_text())["answer"] == "1998"


def test_optional_providers_without_network(tmp_path):
    settings = {"gemini": {"model": "fake", "max_output_tokens": 8,
                            "input_cost_per_million": 1., "output_cost_per_million": 2.},
                "local_hf": {"task": "text2text-generation", "max_new_tokens": 8}}
    calls = []
    def generate_content(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(text="Paris", usage_metadata=SimpleNamespace(
            prompt_token_count=100, candidates_token_count=2))
    remote = AnswerGenerator("gemini", settings, tmp_path / "remote")
    remote.client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    first = remote.generate("Where?", "Paris is in France.")
    assert first["estimated_api_cost"] == pytest.approx(.000104)
    assert remote.generate("Where?", "Paris is in France.")["cache_hit"]
    assert len(calls) == 1 and "Question: Where?" in calls[0]["contents"]
    local = AnswerGenerator("local-hf", settings)
    local.pipeline = lambda prompt, **kwargs: [{"generated_text": "Paris"}]
    assert local.generate("Where?", "Paris is in France.")["answer"] == "Paris"


def test_paired_bootstrap_aligned_and_reproducible():
    a, b = {"x": 1., "y": 2.}, {"y": 1., "x": 0.}
    result = paired_bootstrap(a, b, 100, 42)
    assert result == paired_bootstrap(a, b, 100, 42)
    assert result == {"n": 2, "difference": 1., "ci_low": 1., "ci_high": 1.}
    with pytest.raises(ValueError):
        paired_bootstrap(a, {"x": 0})


def test_forced_stop_reward_and_scoring():
    actions = baseline_actions({"actions": [
        {"action": "EXPAND", "paragraph_id": "b", "new_tokens": 3, "edges_examined": 2},
        {"action": "STOP", "reason": "budget"}]})
    assert len(actions) == 1 and actions[0]["reason"] == "budget"
    config = dict(variant="full", beta=1., shaping_weight=1., cost_coefficient=.1,
                  terminal_quality_weight=1., terminal_sufficiency_bonus=.1,
                  operation_weight=.25, new_paragraph_weight=.25, irrelevant_weight=.5,
                  token_weight=.25, traversal_weight=.25, token_scale=256, traversal_scale=1000)
    reward = EvidenceReward({"q": {"a", "b"}}, config, .99)
    total, parts = replay_reward("q", ["a"], actions, reward)
    assert total == parts[0]["reward_total"]
    row = {"id": "q", "paragraphs": [{"id": "a", "title": "A", "text": "first"},
                                      {"id": "b", "title": "B", "text": "answer"}]}
    result = {"initial_ids": ["a"], "evidence_ids": ["a", "b"], "expansions": 1,
              "retrieved_tokens": 4, "retrieval_seconds": .1, "graph_seconds": .01, "edges_examined": 2}
    ctx = build_context(row, ["a"], nx.Graph(), {"a": 1}, 50, 0) 
    metrics, components = score_question(row, {"has_gold": True, "supporting_ids": ["a", "b"],
                                                "answer": "answer"}, result, actions, ctx, None, 2, reward)
    assert metrics["recovered_all"] == 1 and metrics["answer_in_retrieved_context"] == 1
    assert metrics["answer_em"] is None and metrics["expansion_success_rate"] == 1
    assert components and aggregate([{"metrics": metrics}])["recovery_given_initial_miss"] == 1
    assert action_scores(actions)["stop_count"] == 0


def test_unlabeled_scoring_does_not_invent_gold():
    row = {"id": "q", "paragraphs": [{"id": "a", "title": "A", "text": "text"}]}
    result = {"initial_ids": ["a"], "evidence_ids": ["a"], "expansions": 0,
              "retrieved_tokens": 2, "retrieval_seconds": .1, "graph_seconds": 0., "edges_examined": 0}
    ctx = build_context(row, ["a"], nx.Graph(), {"a": 1}, 50, 0)
    metrics, parts = score_question(row, {"has_gold": False}, result,
        [{"action": 0, "expanded_id": None}], ctx, None, 1, None)
    assert "f1" not in metrics and "answer_em" not in metrics and not parts


def test_unlabeled_comparison_pipeline(tmp_path, monkeypatch):
    from src.evaluation import evaluator
    from src.rl import policy

    run = tmp_path / "run"
    run.mkdir()
    seed_dir = run / "seed-7"
    seed_dir.mkdir()
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "best_policy.zip").write_bytes(b"test checkpoint")
    config = {"seed": 7, "max_expansions": 1, "ppo": {"torch_threads": 1}}
    experiment = {"status": "completed", "seeds": [7], "rl_config": config, "retrieval": {"top_k": 1},
                  "graph": {"hub_degree": 50}, "provenance": {}}
    (run / "experiment.json").write_text(json.dumps(experiment), encoding="utf-8")
    (seed_dir / "manifest.json").write_text(json.dumps({**experiment, "rl_config": config,
        "checkpoint_directory": str(checkpoint_dir)}), encoding="utf-8")
    row = {"id": "q", "question": "Who?", "paragraphs": [
        {"id": "a", "title": "Title", "text": "Text", "original_indices": [0]}]}
    bundle = {"rows": [row], "labels": {"q": {"has_gold": False, "hop_count": 2}},
              "embeddings": SimpleNamespace(scores=lambda qid, ids: [1.] * len(ids)),
              "graph": nx.Graph(), "provenance": {}}
    result = {"question_id": "q", "initial_ids": ["a"], "evidence_ids": ["a"],
              "actions": [{"action": "STOP", "reason": "fixed_stop"}], "expansions": 0,
              "retrieved_tokens": 2, "retrieval_seconds": .01, "graph_seconds": 0., "edges_examined": 0}
    monkeypatch.setattr(evaluator, "load_evaluation_bundle", lambda *args: bundle)
    monkeypatch.setattr(evaluator, "retrieve", lambda *args: result)
    monkeypatch.setattr(policy, "load_policy", lambda *args: object())
    monkeypatch.setattr(evaluator, "GraphRetrievalEnv", lambda *args: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(evaluator, "retrieve_policy", lambda *args: {
        **result, "actions": [{"action": 0, "expanded_id": None, "reason": "stop"}]})
    settings = {"context_token_budget": 50, "relationship_budget_fraction": 0.,
                "provider": "extractive", "generation_cache": "cache", "bootstrap_samples": 10,
                "bootstrap_seed": 42, "confidence_level": .95}
    out = tmp_path / "out"
    report = evaluator.run_comparison(tmp_path, tmp_path, "test", run, out, {}, settings,
                                      no_generation=True)
    assert report["labeled_questions"] == 0
    assert json.loads((out / "paired-bootstrap.json").read_text()) == []
    traces = [json.loads(line) for line in (out / "traces.jsonl").read_text().splitlines()]
    assert len(traces) == 5 and all("f1" not in t["metrics"] for t in traces)
