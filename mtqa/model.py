"""CPU hashed TF-IDF embeddings, bounded graph retrieval and REINFORCE."""
import math
import zlib
import re
import numpy as np
from .data import normalize

DIM = 256
STOP, EXPAND = 0, 1
N_FEATURES = 8

class Embedder:
    """Deterministic dense hashed TF-IDF vectors fitted to the public KB only."""
    def __init__(self, dim=DIM, idf=None):
        self.dim = dim
        self.idf = np.ones(dim, dtype=np.float32) if idf is None else idf

    def bins(self, text):
        return [zlib.crc32(t.encode("utf-8")) % self.dim for t in normalize(text).split()]

    def fit(self, texts):
        df = np.zeros(self.dim, dtype=np.float64)
        n = 0
        for text in texts:
            df[list(set(self.bins(text)))] += 1
            n += 1
        self.idf = (np.log((1 + n) / (1 + df)) + 1).astype(np.float32)
        return self

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in zip(out, texts):
            ids = self.bins(text)
            if ids:
                np.add.at(row, ids, 1)
        out *= self.idf
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        return out

class Index:
    def __init__(self, graph, cache=None):
        self.graph = graph
        from pathlib import Path
        import json
        p = Path(cache) if cache else None
        fingerprint = graph.fingerprint() + f":hashed-tfidf-v1:{DIM}"
        meta = p / "meta.json" if p else None
        valid = bool(meta and meta.exists() and json.loads(meta.read_text())["fingerprint"] == fingerprint
                     and all((p / x).exists() for x in ("edges.npy", "entities.npy", "idf.npy")))
        self.embedder = Embedder()
        if valid:
            self.embedder.idf = np.load(p / "idf.npy")
            self.edges = np.load(p / "edges.npy", mmap_mode="r")
            self.entities = np.load(p / "entities.npy", mmap_mode="r")
        else:
            texts = [graph.text(i) for i in range(len(graph.edges))]
            self.embedder.fit(texts)
            self.edges = self._encode_batches(texts)
            self.entities = self._encode_batches(graph.names)
            if p:
                p.mkdir(parents=True, exist_ok=True)
                np.save(p / "edges.npy", self.edges)
                np.save(p / "entities.npy", self.entities)
                np.save(p / "idf.npy", self.embedder.idf)
                meta.write_text(json.dumps({"fingerprint": fingerprint}), encoding="utf-8")

    def _encode_batches(self, texts):
        out = np.empty((len(texts), self.embedder.dim), dtype=np.float32)
        for start in range(0, len(texts), 2048):
            out[start:start+2048] = self.embedder.encode(texts[start:start+2048])
        return out

    def query(self, question):
        return self.embedder.encode([question])[0]

    @staticmethod
    def rank(ids, scores, k):
        # Stable ID tie-break makes runs deterministic.
        return sorted(ids, key=lambda i: (-float(scores[i]), i))[:k]

    def dense(self, q, k):
        scores = self.edges @ q
        n = min(k, len(scores))
        if not n:
            return []
        cutoff = np.partition(scores, len(scores)-n)[len(scores)-n]
        ids = np.flatnonzero(scores >= cutoff)
        return self.rank(ids, scores, n)

class Env:
    """Bounded expansion over KB edges; literal attributes are terminal."""
    LITERALS = {"has_tags", "has_genre", "in_language", "release_year",
                "has_imdb_rating", "has_imdb_votes"}

    def __init__(self, index, max_steps=4, cost=0.03, k=5, fanout=64):
        if min(max_steps, k, fanout) < 1:
            raise ValueError("limits must be positive")
        self.index, self.g = index, index.graph
        self.limit, self.cost, self.k, self.fanout = max_steps, cost, k, fanout

    def reset(self, q, seeds, gold=None):
        self.node_scores = LazyScores(self.index.entities, q)
        self.scores = LazyScores(self.index.edges, q)
        self.visited = set(seeds)
        self.candidates, self.frontier = set(), set()
        self.steps, self.gold = 0, set(gold or ())
        for seed in sorted(self.visited):
            self._collect(seed)
        self.frontier.difference_update(self.visited)
        return self.features()

    def _collect(self, node):
        edges = self.g.adj[node]
        if len(edges) > self.fanout:
            edges = sorted(edges, key=lambda e: (-self.scores[e], e))[:self.fanout]
        for e in edges:
            self.candidates.add(e)
            h, r, t = self.g.edges[e]
            self.frontier.add(h)
            if r not in self.LITERALS:
                self.frontier.add(t)
        self.frontier.difference_update(self.visited)

    def top(self):
        return self.index.rank(self.candidates, self.scores, self.k)

    def coverage(self):
        if not self.gold:
            return 0.0
        found = {n for e in self.top() for n in (self.g.edges[e][0], self.g.edges[e][2])}
        return len(found & self.gold) / len(self.gold)

    def features(self):
        top = self.top()
        best = self.scores[top[0]] if top else 0.
        last = self.scores[top[-1]] if top else 0.
        vals = self.node_scores.values(sorted(self.frontier))
        return np.array([self.steps/self.limit, math.log1p(len(vals))/8,
                         math.log1p(len(self.candidates))/10, best, last,
                         max(vals) if vals else 0.,
                         sum(vals)/len(vals) if vals else 0.,
                         len(top)/self.k], dtype=np.float32)

    def step(self, action):
        if action not in (STOP, EXPAND):
            raise ValueError("unknown action")
        if action == STOP or not self.frontier or self.steps >= self.limit:
            return self.features(), 0., True
        before = self.coverage()
        node = max(self.frontier, key=lambda n: (self.node_scores[n], -n))
        self.frontier.remove(node)
        self.visited.add(node)
        self._collect(node)
        self.steps += 1
        done = self.steps >= self.limit or not self.frontier
        return self.features(), self.coverage() - before - self.cost, done

class Policy:
    def __init__(self, lr=0.02):
        self.w = np.zeros(N_FEATURES, dtype=np.float32)
        self.b, self.lr = 0., lr
        self.baseline = 0.

    def prob(self, f):
        z = float(np.clip(self.w @ f + self.b, -20, 20))
        return 1 / (1 + math.exp(-z))

    def act(self, f, rng=None):
        p = self.prob(f)
        return int(rng.random() < p) if rng is not None else int(p >= 0.5)

    def update(self, trajectory):
        G = 0.
        dw = np.zeros_like(self.w)
        db = 0.
        for f, a, r, p in reversed(trajectory):
            G += r
            delta = (a-p) * (G-self.baseline)
            dw += delta * f
            db += delta
        norm = float(np.sqrt(dw @ dw + db*db))
        scale = min(1., 1. / max(norm, 1e-9))
        self.w += self.lr * scale * dw
        self.b += self.lr * scale * db
        self.baseline += .01 * (G-self.baseline)
        return G

    def save(self, path):
        np.savez(path, w=self.w, b=self.b, lr=self.lr, baseline=self.baseline)

    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            p = cls(float(data["lr"]))
            p.w = data["w"].copy()
            p.b, p.baseline = float(data["b"]), float(data["baseline"])
        return p

def rollout(env, q, seeds, choose, gold=None):
    f = env.reset(q, seeds, gold)
    trajectory = []
    done = not bool(env.frontier)
    while not done:
        a = choose(f)
        p = 0.  # Filled with the sampling policy probability by the trainer.
        f2, r, done = env.step(a)
        trajectory.append((f, a, r, p))
        f = f2
    return trajectory


class LazyScores:
    """Compute cosine scores only for graph-local candidates."""
    def __init__(self, matrix, query):
        self.matrix, self.query, self.cache = matrix, query, {}

    def __getitem__(self, i):
        i = int(i)
        if i not in self.cache:
            self.cache[i] = float(self.matrix[i] @ self.query)
        return self.cache[i]

    def values(self, ids):
        return [self[i] for i in ids]
