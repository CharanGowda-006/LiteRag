"""Record the runtime and source fingerprints for a reproducibility audit."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("PyYAML", "gdown", "pytest", "numpy", "pandas", "networkx", "spacy",
            "en-core-web-sm", "sentence-transformers", "rank-bm25", "faiss-cpu",
            "matplotlib", "gymnasium", "torch", "stable-baselines3", "transformers",
            "huggingface-hub", "scikit-learn", "google-genai")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/reports/stage10/environment.json")
    args = parser.parse_args()
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    files = [ROOT / "main.py", ROOT / "requirements.txt", ROOT / "requirements-verified-win-py311.txt"]
    files += list((ROOT / "src").rglob("*.py")) + list((ROOT / "configs").glob("*.yaml"))
    files += list((ROOT / "scripts").glob("*.py"))
    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(files)}
    result = {"python": sys.version, "platform": platform.platform(), "packages": versions,
              "source_sha256": hashes}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Environment recorded: {args.output}")


if __name__ == "__main__":
    main()
