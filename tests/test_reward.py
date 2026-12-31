from copy import deepcopy

import pytest
import yaml

from src.rl.reward import EvidenceReward, fbeta


def config():
    from pathlib import Path
    return yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/rl.yaml").read_text(
        encoding="utf-8"))["reward"]


def transition(before, after, done=False, tokens=100, edges=20):
    return {"question_id": "q", "before_ids": list(before), "after_ids": list(after),
            "terminated": done, "new_tokens": tokens, "edges_examined": edges}


def test_fbeta_and_validation():
    assert fbeta({"a", "x"}, {"a", "b"}) == pytest.approx(.5)
    assert fbeta({"a"}, {"a", "b"}, beta=2) == pytest.approx(5 / 9)
    with pytest.raises(ValueError):
        fbeta(set(), set())


def test_potential_telescopes_at_absorbing_terminal():
    cfg = config()
    cfg.update(cost_coefficient=0, terminal_sufficiency_bonus=0)
    gamma = .9
    reward = EvidenceReward({"q": {"a", "b"}}, cfg, gamma, "evidence_only")
    r0, c0 = reward(transition("a", "ab"))
    r1, c1 = reward(transition("ab", "ab", True))
    assert c0["potential_next"] == 1
    assert c1["potential_next"] == 0
    assert r0 + gamma * r1 == pytest.approx(-fbeta({"a"}, {"a", "b"}) + gamma)


def test_cost_variants_and_terminal_quality():
    cfg = config()
    labels = {"q": {"a", "b"}}
    step = transition("a", "ax", done=True)
    results = {variant: EvidenceReward(labels, cfg, .99, variant)(step)[1]
               for variant in ("evidence_only", "expansion_penalty", "token_cost", "full")}
    assert results["evidence_only"]["cost_total"] == 0
    assert results["expansion_penalty"]["cost_operation"] > 0
    assert results["expansion_penalty"]["cost_tokens"] == 0
    assert results["token_cost"]["cost_tokens"] > 0
    assert results["token_cost"]["cost_operation"] == 0
    full = results["full"]
    assert full["cost_irrelevant"] > 0 and full["cost_traversal"] > 0
    assert full["terminal_sufficiency"] == 0
    _, complete = EvidenceReward(labels, cfg, .99)(transition("a", "ab", done=True))
    assert complete["terminal_sufficiency"] == cfg["terminal_sufficiency_bonus"]
    _, stop = EvidenceReward(labels, cfg, .99)(transition("ab", "ab", done=True))
    assert stop["cost_total"] == 0


def test_reward_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        EvidenceReward({"q": set()}, config(), .99)
    with pytest.raises(ValueError):
        EvidenceReward({"q": {"a"}}, config(), 1.1)
    with pytest.raises(ValueError):
        EvidenceReward({"q": {"a"}}, config(), .99)(transition("ab", "a"))
