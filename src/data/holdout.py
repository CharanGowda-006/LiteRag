"""Freeze a labeled holdout from unused official development questions."""
from collections import defaultdict
import json
from pathlib import Path
import random

from .dataset import depth_of, iter_jsonl, parse_row
from .download import sha256
from .preprocess import write_json


def prepare_holdout(raw_dir, samples_dir, processed_dir, size=500, seed=20261229):
    raw_dir, samples_dir, processed_dir = map(Path, (raw_dir, samples_dir, processed_dir))
    source = raw_dir / "musique_ans_v1.0_dev.jsonl"
    manifest_path = processed_dir / "holdout-manifest.json"
    inputs, labels = samples_dir / "holdout.inputs.jsonl", samples_dir / "holdout.labels.jsonl"
    if size < 1:
        raise ValueError("Holdout size must be positive")
    if any(p.exists() for p in (manifest_path, inputs, labels)):
        raise FileExistsError("Holdout artifacts already exist; preserve the frozen split")
    excluded, exclusion_hashes = set(), {}
    for split in ("train", "dev", "test"):
        path = samples_dir / f"{split}.inputs.jsonl"
        excluded.update(row["id"] for row in iter_jsonl(path))
        exclusion_hashes[split] = sha256(path)
    original = json.loads((processed_dir / "manifest.json").read_text(encoding="utf-8"))
    if sha256(source) != original["splits"]["dev"]["source_sha256"]:
        raise ValueError("Official development source differs from the preprocessing manifest")
    if exclusion_hashes["dev"] != original["splits"]["dev"]["inputs_sha256"]:
        raise ValueError("Development sample differs from the preprocessing manifest")
    groups, seen = defaultdict(list), set()
    for row in iter_jsonl(source):
        qid = str(row["id"])
        if qid in seen:
            raise ValueError(f"Duplicate source ID: {qid}")
        seen.add(qid)
        if qid not in excluded:
            groups[depth_of(row)].append(qid)
    total = sum(map(len, groups.values()))
    if size > total:
        raise ValueError(f"Only {total} unused development questions are available")
    quotas = {d: size * len(ids) / total for d, ids in groups.items()}
    counts = {d: int(q) for d, q in quotas.items()}
    for d in sorted(groups, key=lambda d: (-(quotas[d] - counts[d]), d))[:size - sum(counts.values())]:
        counts[d] += 1
    rng = random.Random(seed)
    selected = {qid for d in sorted(groups) for qid in rng.sample(groups[d], counts[d])}
    if selected & excluded or len(selected) != size:
        raise RuntimeError("Holdout disjointness check failed")
    samples_dir.mkdir(parents=True, exist_ok=True)
    with inputs.open("x", encoding="utf-8") as public, labels.open("x", encoding="utf-8") as gold:
        for row in iter_jsonl(source):
            if str(row["id"]) in selected:
                record, annotation = parse_row(row)
                if not annotation["has_gold"] or not annotation["supporting_ids"]:
                    raise ValueError(f"Missing holdout labels: {row['id']}")
                public.write(json.dumps(record, ensure_ascii=False) + "\n")
                gold.write(json.dumps(annotation, ensure_ascii=False) + "\n")
    manifest = {"schema_version": 1, "source": "official MuSiQue answerable dev",
                "source_sha256": sha256(source), "exclusion_inputs_sha256": exclusion_hashes,
                "seed": seed, "questions": size, "hop_counts": counts,
                "inputs_sha256": sha256(inputs), "labels_sha256": sha256(labels),
                "selection": "proportional hop-stratified sample excluding existing train/dev/test IDs"}
    write_json(manifest_path, manifest)
    return manifest


def verify_holdout(samples_dir):
    samples_dir = Path(samples_dir)
    manifest = json.loads((samples_dir.parent / "holdout-manifest.json").read_text(encoding="utf-8"))
    for kind in ("inputs", "labels"):
        if sha256(samples_dir / f"holdout.{kind}.jsonl") != manifest[f"{kind}_sha256"]:
            raise ValueError(f"Frozen holdout {kind} changed")
    holdout = {row["id"] for row in iter_jsonl(samples_dir / "holdout.inputs.jsonl")}
    if len(holdout) != manifest["questions"]:
        raise ValueError("Frozen holdout count changed")
    for split, expected in manifest["exclusion_inputs_sha256"].items():
        path = samples_dir / f"{split}.inputs.jsonl"
        if sha256(path) != expected or holdout & {row["id"] for row in iter_jsonl(path)}:
            raise ValueError(f"Holdout exclusion set changed: {split}")
    return manifest
