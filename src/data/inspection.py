"""Summarize official split structure without retaining paragraph text."""
from collections import Counter
from pathlib import Path

from .dataset import depth_of, iter_jsonl
from .download import SPLITS, sha256


def inspect(raw_dir):
    result = {}
    seen = set()
    for split in SPLITS:
        path = Path(raw_dir) / f"musique_ans_v1.0_{split}.jsonl"
        depths, paragraphs, support = Counter(), Counter(), Counter()
        ids = set()
        for row in iter_jsonl(path):
            qid = str(row["id"])
            if qid in ids or qid in seen:
                raise ValueError(f"Repeated question ID: {qid}")
            ids.add(qid)
            depths[depth_of(row)] += 1
            paragraphs[len(row["paragraphs"])] += 1
            key = (str(sum(bool(p.get("is_supporting")) for p in row["paragraphs"]))
                   if all("is_supporting" in p for p in row["paragraphs"]) else "unavailable")
            support[key] += 1
        seen.update(ids)
        result[split] = {"questions": len(ids), "hop_counts": dict(sorted(depths.items())),
                         "paragraph_counts": dict(sorted(paragraphs.items())),
                         "support_counts": dict(sorted(support.items())), "sha256": sha256(path)}
    return result
