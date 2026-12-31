from copy import deepcopy

import networkx as nx
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from src.graph.construction import graph_cache_matches
from src.rl.environment import EXPAND, STOP, GraphRetrievalEnv
from src.rl.state import DEFAULT_FEATURES


class Scores:
    def scores(self, qid, ids):
        return np.array([{"a": .9, "b": .8, "c": .7}[p] for p in ids])

    def question_vector(self, qid):
        return np.array([-1., 0., 1.], dtype=np.float32)


@pytest.fixture
def parts(monkeypatch):
    monkeypatch.setattr("src.retrieval.anchors.bm25_scores",
                        lambda question, paragraphs, **kw: np.zeros(len(paragraphs)))
    graph = nx.Graph()
    graph.graph["query_entities"] = {"q1": ["ada"], "q2": ["ada"]}
    graph.add_node("e:ada", kind="entity", community=0, paragraph_degree=3)
    for p in "abc":
        graph.add_node("p:" + p, kind="paragraph", entities=["ada"], communities=[0])
        graph.add_edge("p:" + p, "e:ada", relations={"membership": 1})
    graph.add_node("p:outside", kind="paragraph", entities=[], communities=[])
    graph.add_edge("p:a", "p:outside", relations={"semantic": .9})
    rows = [{"id": q, "question": "Who is Ada?", "paragraphs": [
        {"id": p, "title": p, "text": "Ada " + p, "original_indices": [i]}
        for i, p in enumerate("abc")]} for q in ("q1", "q2")]
    retrieval = {"top_k": 1, "weights": {"semantic": 1, "lexical": 0, "community": 0}, "bm25": {}}
    graph_config = {"hub_degree": 50, "threshold_low": .05, "threshold_high": .2, "max_depth": 3}
    config = {"max_expansions": 2, "episode_cache_size": 2, "context_token_scale": 100,
              "confidence_top_m": 3, "confidence_semantic_weight": .5,
              "query_embedding_dimensions": 0, "state_features": list(DEFAULT_FEATURES)}
    return rows, Scores(), graph, retrieval, graph_config, config


def test_gymnasium_contract(parts):
    env = GraphRetrievalEnv(*parts)
    check_env(env, skip_render_check=True)
    obs, info = env.reset(seed=12)
    assert obs.shape == (14,) and obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert info["expansions"] == 0


def test_stop_expand_and_budget(parts):
    env = GraphRetrievalEnv(*parts)
    _, initial = env.reset(options={"question_id": "q1"})
    _, reward, done, truncated, info = env.step(STOP)
    assert done and not truncated and reward == 0
    assert info["termination_reason"] == "stop"
    with pytest.raises(RuntimeError):
        env.step(EXPAND)
    env.reset(options={"question_id": "q1"})
    _, _, done, _, info = env.step(EXPAND)
    assert not done and info["expansions"] == 1
    _, _, done, truncated, info = env.step(EXPAND)
    assert done and not truncated and info["termination_reason"] == "budget"
    assert set(info["evidence_ids"]) == set("abc") and "outside" not in info["evidence_ids"]
    assert initial["initial_ids"] == ["a"]


def test_empty_frontier_and_invalid_action(parts):
    parts[4]["max_depth"] = 0
    env = GraphRetrievalEnv(*parts)
    env.reset(seed=1)
    with pytest.raises(ValueError):
        env.step(2)
    _, _, done, _, info = env.step(EXPAND)
    assert done and info["termination_reason"] == "empty_frontier"
    assert info["expansions"] == 0


def test_seed_features_and_query_embedding(parts):
    parts[-1]["state_features"] = ["remaining_budget", "context_fraction", "max_frontier_score"]
    parts[-1]["query_embedding_dimensions"] = 3
    env = GraphRetrievalEnv(*parts)
    first, info = env.reset(seed=99)
    second, info2 = env.reset(seed=99)
    assert np.array_equal(first, second) and info["question_id"] == info2["question_id"]
    assert first.shape == (6,) and np.allclose(first[-3:], [0, .5, 1])
    assert first[0] == 1 and env.observation_space.contains(first)
    parts[-1]["state_features"] = ["is_supporting"]
    with pytest.raises(ValueError, match="Invalid state features"):
        GraphRetrievalEnv(*parts)


def test_reject_annotations_and_reward_hook(parts):
    bad = deepcopy(parts[0])
    bad[0]["answer"] = "gold"
    with pytest.raises(ValueError, match="inference-only"):
        GraphRetrievalEnv(bad, *parts[1:])
    seen = []
    def reward(transition):
        seen.append(transition)
        return .25, {"example": .25}
    env = GraphRetrievalEnv(*parts, reward_fn=reward)
    env.reset(options={"question_id": "q1"})
    _, value, _, _, info = env.step(EXPAND)
    assert value == .25 and info["reward_components"] == {"example": .25}
    assert seen[0]["expanded_id"] == "b" and "gold" not in seen[0]
    assert seen[0]["after_ids"] == ["a", "b"]


def test_runtime_settings_do_not_invalidate_graph():
    before = {"source_sha256": "x", "config": {"hub_degree": 100, "threshold_low": .3,
                                                "semantic_neighbors": 2}}
    after = {"source_sha256": "x", "config": {"hub_degree": 50, "threshold_low": .05,
                                               "semantic_neighbors": 2}}
    assert graph_cache_matches(before, after)
    after["config"]["semantic_neighbors"] = 3
    assert not graph_cache_matches(before, after)


def test_ppo_training_checkpoint_smoke(parts, tmp_path):
    pytest.importorskip("stable_baselines3")
    import yaml
    from pathlib import Path
    from src.rl.train import train_ppo
    from src.rl.policy import load_policy
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/rl.yaml").read_text(
        encoding="utf-8"))
    config.update(parts[-1])
    config["ppo"].update(total_timesteps=8, rollout_steps=8, batch_size=4, epochs=1,
                         checkpoint_frequency=4, torch_threads=1)
    out, checkpoints = tmp_path / "logs", tmp_path / "checkpoints"
    result = train_ppo(*parts[:5], config, {"q1": {"a", "b"}, "q2": {"a", "c"}},
                       42, out, checkpoints)
    assert result["actual_timesteps"] == 8
    assert (checkpoints / "policy.zip").exists() and (checkpoints / "step-4.zip").exists()
    assert (out / "steps.jsonl").stat().st_size > 0
    policy = load_policy(checkpoints / "policy.zip")
    obs, _ = GraphRetrievalEnv(*parts).reset(seed=42)
    action, _ = policy.predict(obs, deterministic=True)
    assert int(action) in (STOP, EXPAND)


def test_validation_callback_and_best_checkpoint(parts, tmp_path):
    pytest.importorskip("stable_baselines3")
    import json
    from pathlib import Path
    import yaml
    from src.rl.experiments import validation_bundle
    from src.rl.train import train_ppo
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/rl.yaml").read_text(
        encoding="utf-8"))
    config.update(parts[-1])
    config["ppo"].update(total_timesteps=16, rollout_steps=8, batch_size=4, epochs=1,
                         checkpoint_frequency=0, torch_threads=1)
    config["validation"].update(frequency=8, max_questions=None)
    labels = {"q1": {"supporting_ids": {"a", "b"}, "hop_count": 2},
              "q2": {"supporting_ids": {"a", "c"}, "hop_count": 3}}
    bundle = {"rows": parts[0], "embeddings": parts[1], "graph": parts[2], "labels": labels}
    validation = validation_bundle(bundle, parts[3], parts[4], config)
    out, checkpoints = tmp_path / "logs", tmp_path / "checkpoints"
    result = train_ppo(*parts[:5], config, {q: x["supporting_ids"] for q, x in labels.items()},
                       42, out, checkpoints, validation=validation)
    assert (checkpoints / "best_policy.zip").exists()
    assert (out / "final-validation-traces.jsonl").exists()
    assert result["validation"]["best"]["overall"]["questions"] == 2
    assert set(result["validation"]["final"]["by_hop"]) == {"2", "3"}
    traces = [json.loads(s) for s in (out / "best-validation-traces.jsonl").read_text(
        encoding="utf-8").splitlines()]
    assert len(traces) == 2 and all("supporting_ids" not in r for r in traces)


def test_stop_frontier_diagnostic_replays_policy(parts):
    from src.rl.validation_diagnostics import frontier_stop_counts, trace_counts
    env = GraphRetrievalEnv(*parts)
    _, info = env.reset(options={"question_id": "q1"})
    _, _, _, _, info = env.step(EXPAND)
    _, _, _, _, info = env.step(STOP)
    bundle = {"embeddings": parts[1], "graph": parts[2],
              "labels": {"q1": {"supporting_ids": {"a", "c"}}}}
    counts = frontier_stop_counts(info, parts[0][0], bundle, parts[4])
    assert counts["stops_checked"] == 1 and counts["stop_with_gold_top1"] == 1
    assert trace_counts(info, {"a", "c"})["irrelevant_expansions"] == 1
