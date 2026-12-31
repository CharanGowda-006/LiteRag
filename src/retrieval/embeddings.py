"""Versioned, split-specific normalized embedding caches."""
import json
from pathlib import Path

import numpy as np

from src.data.dataset import iter_jsonl
from src.data.download import sha256


def input_path(samples_dir, split):
    return Path(samples_dir) / f"{split}.inputs.jsonl"


def build_embeddings(samples_dir, split, config, force=False):
    source = input_path(samples_dir, split)
    directory = Path(config["embedding_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{split}.npz"
    metadata = directory / f"{split}.json"
    signature = {"schema": 1, "source_sha256": sha256(source),
                 "model": config["model"], "revision": config.get("model_revision"),
                 "normalized": True}
    if not force and target.exists() and metadata.exists():
        if json.loads(metadata.read_text(encoding="utf-8")) == signature:
            return target
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(config["model"], device=config.get("device", "cpu"),
                                revision=config.get("model_revision"))
    paragraphs, questions = {}, {}
    for row in iter_jsonl(source):
        questions[row["id"]] = row["question"]
        for p in row["paragraphs"]:
            paragraphs[p["id"]] = p["title"] + "\n" + p["text"]
    pids, qids = list(paragraphs), list(questions)
    def encode(texts):
        return np.asarray(model.encode(texts, batch_size=config["batch_size"],
                                       normalize_embeddings=True, convert_to_numpy=True,
                                       show_progress_bar=True), dtype=np.float32)
    pv = encode(list(paragraphs.values()))
    qv = encode(list(questions.values()))
    temporary = target.with_suffix(".tmp.npz")
    np.savez(temporary, paragraph_ids=np.array(pids), paragraph_vectors=pv,
             question_ids=np.array(qids), question_vectors=qv)
    temporary.replace(target)
    metadata.write_text(json.dumps(signature, indent=2), encoding="utf-8")
    return target


class EmbeddingStore:
    def __init__(self, path, source=None, config=None, score_cache=None):
        path = Path(path)
        self.path = path
        self.cached_scores = None
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if source and meta["source_sha256"] != sha256(source):
            raise ValueError(f"Stale embeddings: {path}")
        if config and (meta["model"] != config["model"] or
                       meta["revision"] != config.get("model_revision")):
            raise ValueError(f"Embedding model mismatch: {path}")
        with np.load(path, allow_pickle=False) as data:
            self.pids = {str(x): i for i, x in enumerate(data["paragraph_ids"])}
            self.qids = {str(x): i for i, x in enumerate(data["question_ids"])}
            self.pv = data["paragraph_vectors"]
            self.qv = data["question_vectors"]
        if score_cache:
            from .score_cache import load_scores
            self.cached_scores = load_scores(score_cache, path, meta["source_sha256"])

    def paragraph_vectors(self, ids):
        return np.ascontiguousarray(self.pv[[self.pids[x] for x in ids]], dtype=np.float32)

    def question_vector(self, qid):
        return np.ascontiguousarray(self.qv[self.qids[qid]], dtype=np.float32)

    def scores(self, qid, ids):
        """Exact cosine scores using a candidate-restricted CPU FAISS index."""
        if not ids:
            return np.empty(0, dtype=np.float32)
        if self.cached_scores is not None:
            return np.asarray([self.cached_scores[qid][pid] for pid in ids], dtype=np.float32)
        import faiss
        vectors = self.paragraph_vectors(ids)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        scores, positions = index.search(self.question_vector(qid)[None, :], len(ids))
        result = np.empty(len(ids), dtype=np.float32)
        result[positions[0]] = scores[0]
        return result
