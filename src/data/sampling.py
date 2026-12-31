"""Deterministic proportional sampling within each official split."""
from collections import Counter, defaultdict
import random

from .dataset import depth_of, iter_jsonl


def sample_ids(path, size, seed):
    groups = defaultdict(list)
    seen = set()
    for row in iter_jsonl(path):
        qid = str(row["id"])
        if qid in seen:
            raise ValueError(f"Duplicate question ID: {qid}")
        seen.add(qid)
        groups[depth_of(row)].append(qid)
    total = len(seen)
    if size < 0 or size > total:
        raise ValueError(f"Requested {size} questions from {total}")
    if not total:
        return set(), {}
    quotas = {depth: size * len(ids) / total for depth, ids in groups.items()}
    counts = {depth: int(value) for depth, value in quotas.items()}
    remainder = size - sum(counts.values())
    for depth in sorted(groups, key=lambda d: (-(quotas[d] - counts[d]), d))[:remainder]:
        counts[depth] += 1
    rng = random.Random(seed)
    selected = set()
    for depth in sorted(groups):
        selected.update(rng.sample(groups[depth], counts[depth]))
    return selected, {str(depth): counts[depth] for depth in sorted(counts)}
