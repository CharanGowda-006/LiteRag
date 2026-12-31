"""Prepare public and annotation files without mixing official splits."""
from collections import Counter
import json
from pathlib import Path

from .dataset import iter_jsonl, parse_row
from .download import SPLITS, sha256
from .sampling import sample_ids


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def preprocess(config, sizes=None, seed=None):
    raw = Path(config["raw_dir"])
    out = Path(config["samples_dir"])
    out.mkdir(parents=True, exist_ok=True)
    sizes = sizes or config["sizes"]
    seed = config["seed"] if seed is None else seed
    manifest = {"schema_version": 1, "seed": seed, "splits": {}}
    all_ids = set()
    for split in SPLITS:
        source = raw / f"musique_ans_v1.0_{split}.jsonl"
        selected, depths = sample_ids(source, int(sizes[split]), seed)
        if selected & all_ids:
            raise ValueError("Question IDs overlap across official splits")
        all_ids.update(selected)
        public_path = out / f"{split}.inputs.jsonl"
        labels_path = out / f"{split}.labels.jsonl"
        count, labeled = 0, 0
        with public_path.open("w", encoding="utf-8") as inputs, labels_path.open("w", encoding="utf-8") as labels:
            for row in iter_jsonl(source):
                if str(row["id"]) not in selected:
                    continue
                public, annotation = parse_row(row)
                labeled += int(annotation["has_gold"])
                inputs.write(json.dumps(public, ensure_ascii=False) + "\n")
                labels.write(json.dumps(annotation, ensure_ascii=False) + "\n")
                count += 1
        manifest["splits"][split] = {"count": count, "labeled_count": labeled, "hop_counts": depths,
                                    "source_sha256": sha256(source),
                                    "inputs_sha256": sha256(public_path),
                                    "labels_sha256": sha256(labels_path)}
    Path(config["processed_dir"]).mkdir(parents=True, exist_ok=True)
    write_json(Path(config["processed_dir"]) / "manifest.json", manifest)
    return manifest
