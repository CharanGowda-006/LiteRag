"""Gymnasium environment for bounded, candidate-restricted graph retrieval."""
from collections import OrderedDict
from dataclasses import dataclass

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from src.graph.expansion import GraphFrontier
from src.retrieval.anchors import score_candidates
from src.retrieval.baselines import token_count
from .state import build_state, feature_names

STOP = 0
EXPAND = 1


@dataclass
class PreparedQuestion:
    row: dict
    anchors: list
    semantic: dict
    token_sizes: dict
    query_vector: object = None


class GraphRetrievalEnv(gym.Env):
    """Two actions per episode. Rewards are zero until a reward function is supplied.

    reward_fn receives a gold-free transition dictionary. A training-only
    implementation may look up annotations separately by question_id.
    """
    metadata = {"render_modes": []}

    def __init__(self, rows, embeddings, graph, retrieval_config, graph_config, config,
                 reward_fn=None):
        super().__init__()
        self.rows = list(rows)
        if not self.rows:
            raise ValueError("At least one input question is required")
        self.by_id = {}
        for row in self.rows:
            if set(row) != {"id", "question", "paragraphs"}:
                raise ValueError("Environment requires inference-only question records")
            for paragraph in row["paragraphs"]:
                if set(paragraph) != {"id", "title", "text", "original_indices"}:
                    raise ValueError("Environment requires inference-only paragraph records")
            if row["id"] in self.by_id:
                raise ValueError(f"Duplicate question ID: {row['id']}")
            self.by_id[row["id"]] = row
        self.embeddings, self.graph = embeddings, graph
        self.retrieval_config, self.graph_config, self.config = retrieval_config, graph_config, config
        self.reward_fn = reward_fn
        self.budget = int(config["max_expansions"])
        self.max_depth = int(graph_config["max_depth"])
        self.cache_size = int(config.get("episode_cache_size", 0))
        self.query_dims = int(config.get("query_embedding_dimensions", 0))
        if self.budget < 0 or self.max_depth < 0 or self.cache_size < 0 or self.query_dims < 0:
            raise ValueError("Budget, depth, cache size and query dimensions must be nonnegative")
        if int(retrieval_config["top_k"]) < 1:
            raise ValueError("top_k must be positive")
        self.feature_names = feature_names(config)
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(0.0, 1.0,
            shape=(len(self.feature_names) + self.query_dims,), dtype=np.float32)
        self._cache = OrderedDict()
        self._needs_reset = True

    def _prepare(self, row):
        qid = row["id"]
        if qid in self._cache:
            self._cache.move_to_end(qid)
            return self._cache[qid]
        ranked = score_candidates(row, self.embeddings, self.graph,
                                  self.retrieval_config, self.graph_config)
        anchors = [r["paragraph_id"] for r in ranked[:self.retrieval_config["top_k"]]]
        semantic = {r["paragraph_id"]: r["semantic"] for r in ranked}
        sizes = {p["id"]: token_count(p["title"] + " " + p["text"]) for p in row["paragraphs"]}
        vector = self.embeddings.question_vector(qid) if self.query_dims else None
        prepared = PreparedQuestion(row, anchors, semantic, sizes, vector)
        if self.cache_size:
            self._cache[qid] = prepared
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return prepared

    def _observation(self):
        p = self.prepared
        return build_state(p.row, self.graph, p.anchors, self.evidence, p.semantic,
                           self.frontier, self.expansions, self.budget, self.depth,
                           self.max_depth, self.config, p.query_vector)

    def _info(self, reason=None, reward_components=None):
        return {"question_id": self.prepared.row["id"],
                "initial_ids": list(self.prepared.anchors), "evidence_ids": list(self.evidence),
                "expansions": self.expansions, "depth": self.depth,
                "frontier_size": len(self.frontier.items), "threshold": self.frontier.threshold,
                "edges_examined": self.frontier.edges_examined, "termination_reason": reason,
                "action_trace": [dict(a) for a in self.trace],
                "reward_components": dict(reward_components or {})}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "question_id" in options:
            qid = str(options["question_id"])
            if qid not in self.by_id:
                raise ValueError(f"Unknown question ID: {qid}")
            row = self.by_id[qid]
        else:
            row = self.rows[int(self.np_random.integers(len(self.rows)))]
        self.prepared = self._prepare(row)
        self.evidence = list(self.prepared.anchors)
        self.expansions, self.depth, self.trace = 0, 0, []
        self.frontier = GraphFrontier(self.graph, self.prepared.semantic, self.evidence,
            self.prepared.semantic, self.graph_config,
            max((self.prepared.semantic[p] for p in self.evidence), default=0.0))
        self._needs_reset = False
        return self._observation(), self._info()

    def step(self, action):
        if self._needs_reset:
            raise RuntimeError("Call reset() before stepping or after episode termination")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action}; expected STOP=0 or EXPAND=1")
        action = int(action)
        before = list(self.evidence)
        edges_before = self.frontier.edges_examined
        frontier_before = set(self.frontier.items)
        expanded, reason = None, None
        if action == STOP:
            reason = "stop"
        elif self.expansions >= self.budget:
            reason = "budget"
        else:
            item = self.frontier.expand()
            if item is None:
                reason = "empty_frontier"
            else:
                expanded = item.paragraph_id
                self.evidence.append(expanded)
                self.expansions += 1
                self.depth = max(self.depth, item.depth)
                if self.expansions >= self.budget:
                    reason = "budget"
                elif not self.frontier.items:
                    reason = "empty_frontier"
        terminated = reason is not None
        transition = {"question_id": self.prepared.row["id"], "action": action,
                      "before_ids": before, "after_ids": list(self.evidence),
                      "expanded_id": expanded, "new_tokens": self.prepared.token_sizes.get(expanded, 0),
                      "edges_examined": self.frontier.edges_examined - edges_before,
                      "expansions": self.expansions, "depth": self.depth,
                      "terminated": terminated, "reason": reason}
        reward, components = 0.0, {}
        if self.reward_fn is not None:
            result = self.reward_fn(transition)
            if isinstance(result, tuple):
                reward, components = result
            else:
                reward = result
            reward = float(reward)
            if not np.isfinite(reward):
                raise ValueError("Reward must be finite")
        self.trace.append({"action": action, "expanded_id": expanded, "reason": reason,
                           "new_tokens": transition["new_tokens"],
                           "edges_examined": transition["edges_examined"],
                           "new_frontier": sorted(set(self.frontier.items) - frontier_before)})
        self._needs_reset = terminated
        return self._observation(), reward, terminated, False, self._info(reason, components)
