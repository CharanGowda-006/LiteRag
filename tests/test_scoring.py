import json
import importlib.util

import numpy as np
import pytest

from src.retrieval.embeddings import EmbeddingStore
from src.retrieval.lexical import bm25_scores
from src.retrieval.score_cache import ensure_score_cache


def test_faiss_and_bm25(tmp_path):
    if importlib.util.find_spec("faiss") is None:
        pytest.skip("FAISS is not installed")
    pytest.importorskip("rank_bm25")
    target = tmp_path / "dev.npz"
    np.savez(target, paragraph_ids=np.array(["a", "b"]),
             paragraph_vectors=np.array([[1, 0], [0, 1]], dtype="float32"),
             question_ids=np.array(["q"]), question_vectors=np.array([[1, 0]], dtype="float32"))
    source = tmp_path / "dev.inputs.jsonl"
    source.write_text(json.dumps({"id": "q", "paragraphs": [{"id": "a"}, {"id": "b"}]}) + "\n",
                      encoding="utf-8")
    from src.data.download import sha256
    target.with_suffix(".json").write_text(json.dumps({"schema": 1, "source_sha256": sha256(source)}),
                                          encoding="utf-8")
    scores = ensure_score_cache(source, target)
    store = EmbeddingStore(target, source, score_cache=scores)
    assert np.allclose(store.scores("q", ["b", "a"]), [0, 1])
    paragraphs = [{"title": "Ada", "text": "mathematics"},
                  {"title": "Ocean", "text": "water"},
                  {"title": "Forest", "text": "trees"},
                  {"title": "Mountain", "text": "rocks"}]
    scores = bm25_scores("Ada", paragraphs)
    assert scores[0] > scores[1]
