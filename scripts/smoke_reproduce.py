"""Rebuild a small isolated pipeline from local MuSiQue files and model caches."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import yaml

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, help="New or empty scratch directory")
    parser.add_argument("--raw-dir", default=str(ROOT / "data/raw"))
    parser.add_argument("--hf-home", help="Optional Hugging Face cache directory")
    parser.add_argument("--offline", action="store_true", help="Use only cached model files")
    args = parser.parse_args()
    work, raw = Path(args.work_dir).resolve(), Path(args.raw_dir).resolve()
    if work == ROOT or ROOT in work.parents or (work.exists() and any(work.iterdir())):
        raise ValueError("Choose an empty scratch directory outside the project")
    for split in ("train", "dev", "test"):
        if not (raw / f"musique_ans_v1.0_{split}.jsonl").is_file():
            raise FileNotFoundError(f"Missing local {split} source in {raw}")
    work.mkdir(parents=True, exist_ok=True)
    for directory in ("src", "configs"):
        shutil.copytree(ROOT / directory, work / directory,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(ROOT / "main.py", work / "main.py")
    config_path = work / "configs/dataset.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config.update({"raw_dir": str(raw), "processed_dir": "data/processed",
                   "samples_dir": "data/processed/samples",
                   "sizes": {"train": 12, "dev": 6, "test": 4}})
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"})
    if args.hf_home:
        env["HF_HOME"] = str(Path(args.hf_home).resolve())
    if args.offline:
        env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    commands = [
        ["preprocess"],
        ["embed", "--split", "all"],
        ["build-graph", "--split", "all"],
        ["cache-scores", "--split", "all"],
        ["train-seeds", "--run-name", "stage10-smoke", "--seeds", "42", "123", "2026",
         "--timesteps", "32", "--rollout-steps", "16", "--batch-size", "8",
         "--checkpoint-frequency", "16", "--validation-frequency", "16"],
        ["compare", "--run-dir", "results/rl/stage10-smoke", "--split", "dev",
         "--bootstrap-samples", "100", "--output", "results/evaluation/smoke-dev"],
        ["prepare-holdout", "--size", "6"],
        ["embed", "--split", "holdout"],
        ["build-graph", "--split", "holdout"],
        ["cache-scores", "--split", "holdout"],
        ["compare", "--run-dir", "results/rl/stage10-smoke", "--split", "holdout",
         "--bootstrap-samples", "100", "--output", "results/evaluation/smoke-holdout"],
        ["compare", "--run-dir", "results/rl/stage10-smoke", "--split", "test",
         "--no-generation", "--output", "results/evaluation/smoke-test"],
    ]
    timings = []
    for index, command in enumerate(commands, 1):
        print(f"Smoke step {index}/{len(commands)} {command[0]}", flush=True)
        start = perf_counter()
        log = work / f"step-{index:02d}.log"
        with log.open("wb") as stream:
            result = subprocess.run([sys.executable, "main.py", *command], cwd=work, env=env,
                                    stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Smoke step {index} failed with code {result.returncode}. See {log}")
        timings.append({"command": command, "seconds": perf_counter() - start})
    checks = {}
    for split, count in (("dev", 6), ("holdout", 6), ("test", 4)):
        directory = work / f"results/evaluation/smoke-{split}"
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest["status"] != "completed" or manifest["questions"] != count:
            raise ValueError(f"Unexpected {split} evaluation")
        if manifest["labeled_questions"] != (0 if split == "test" else count):
            raise ValueError(f"Unexpected {split} label count")
        checks[split] = {"questions": count, "methods": len(manifest["methods"]),
                         "trace_sha256": digest(directory / "traces.jsonl")}
    trace = work / "results/evaluation/smoke-dev/traces.jsonl"
    with trace.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            if item["method"].startswith("ppo_seed_"):
                seed = item["method"].removeprefix("ppo_seed_")
                old = work / f"results/rl/stage10-smoke/seed-{seed}/best-validation-traces.jsonl"
                with old.open(encoding="utf-8") as saved:
                    record = next(r for r in map(json.loads, saved) if r["question_id"] == item["question_id"])
                if item["evidence_ids"] != record["evidence_ids"] or abs(item["metrics"]["f1"] - record["f1"]) > 1e-9:
                    raise ValueError("Checkpoint replay differs from validation")
    result = {"status": "passed", "python": sys.version, "offline": args.offline,
              "raw_source_sha256": {split: digest(raw / f"musique_ans_v1.0_{split}.jsonl")
                                    for split in ("train", "dev", "test")},
              "evaluations": checks, "steps": timings}
    (work / "smoke-verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Smoke verification passed. Results: {work / 'smoke-verification.json'}")


if __name__ == "__main__":
    main()
