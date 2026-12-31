"""Compute FAISS scores in a separate process for PyTorch/FAISS coexistence."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from src.data.dataset import iter_jsonl
from src.data.download import sha256


def signature(embedding_path, source_hash):
    return {"schema_version": 1, "source_sha256": source_hash,
            "embedding_sha256": sha256(embedding_path), "method": "faiss-cpu-flat-ip"}


def load_scores(path, embedding_path, source_hash):
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if meta != signature(embedding_path, source_hash):
        raise ValueError(f"Stale semantic score cache: {path}")
    with np.load(path, allow_pickle=False) as data:
        qids, offsets, pids, values = (data[k] for k in
                                      ("question_ids", "offsets", "paragraph_ids", "scores"))
        return {str(q): {str(pids[j]): float(values[j]) for j in range(int(offsets[i]), int(offsets[i+1]))}
                for i, q in enumerate(qids)}


def ensure_score_cache(source, embedding_path):
    """Run FAISS outside the PPO process, including on Windows."""
    source, embedding_path = Path(source).resolve(), Path(embedding_path).resolve()
    target = embedding_path.with_suffix(".scores.npz")
    meta = target.with_suffix(".json")
    expected = signature(embedding_path, sha256(source))
    if target.exists() and meta.exists():
        if json.loads(meta.read_text(encoding="utf-8")) == expected:
            return target
    root = Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable, "-m", "src.retrieval.score_cache", "--source", str(source),
                    "--embeddings", str(embedding_path), "--output", str(target)],
                   cwd=root, check=True)
    return target


def build_scores(source, embedding_path, output):
    import faiss
    from .embeddings import EmbeddingStore
    faiss.omp_set_num_threads(1)
    source, output = Path(source), Path(output)
    store = EmbeddingStore(embedding_path, source)
    qids, offsets, pids, values = [], [0], [], []
    for row in iter_jsonl(source):
        ids = [p["id"] for p in row["paragraphs"]]
        qids.append(row["id"])
        pids.extend(ids)
        values.extend(store.scores(row["id"], ids).tolist())
        offsets.append(len(pids))
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        np.savez(temp, question_ids=np.array(qids), offsets=np.array(offsets, dtype=np.int64),
                 paragraph_ids=np.array(pids), scores=np.array(values, dtype=np.float32))
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    meta = signature(embedding_path, sha256(source))
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    build_scores(args.source, args.embeddings, args.output)
