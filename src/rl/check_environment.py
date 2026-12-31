"""Gymnasium compliance and deterministic transition smoke tests."""
from collections import Counter

import numpy as np
from gymnasium.utils.env_checker import check_env

from src.retrieval.baselines import retrieve
from .environment import EXPAND, STOP


def check_transitions(env, episodes=20, seed=42):
    if episodes < 1:
        raise ValueError("episodes must be positive")
    check_env(env, skip_render_check=True)
    rng = np.random.default_rng(seed)
    qids = list(env.by_id)
    selected = rng.choice(qids, size=min(episodes, len(qids)), replace=False).tolist()
    results = {}
    for name, action in (("stop", STOP), ("expand", EXPAND)):
        reasons = Counter()
        expansions = []
        for qid in selected:
            obs, info = env.reset(seed=seed, options={"question_id": qid})
            assert env.observation_space.contains(obs)
            done = False
            for _ in range(env.budget + 2):
                obs, reward, terminated, truncated, info = env.step(action)
                assert env.observation_space.contains(obs)
                assert np.isfinite(reward) and not truncated
                assert len(info["evidence_ids"]) == len(set(info["evidence_ids"]))
                assert info["expansions"] <= env.budget
                if terminated:
                    done = True
                    break
            assert done, "Episode did not terminate within its budget"
            mode = "never_expand" if action == STOP else "always_expand"
            reference = retrieve(env.by_id[qid], env.embeddings, env.graph, env.retrieval_config,
                                 env.graph_config, {"max_expansions": env.budget, "seed": seed}, mode)
            assert info["evidence_ids"] == reference["evidence_ids"], f"{mode} evidence mismatch"
            assert info["expansions"] == reference["expansions"], f"{mode} budget mismatch"
            reasons[info["termination_reason"]] += 1
            expansions.append(info["expansions"])
        results[name] = {"episodes": len(selected), "mean_expansions": float(np.mean(expansions)),
                         "termination_reasons": dict(reasons)}
    env.close()
    return {"gymnasium_check": "passed", "baseline_parity": "passed", "seed": seed,
            "observation_shape": list(env.observation_space.shape),
            "reward": "zero unless a reward function is supplied", "policies": results}
