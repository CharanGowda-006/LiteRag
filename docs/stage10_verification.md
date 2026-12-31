# Stage 10 reproducibility verification

## Checks completed

- The full test suite passed with 41 tests.
- The installed evaluation environment passed pip check.
- An isolated offline smoke run rebuilt small train, dev, holdout and test samples from the local official JSONL files. It regenerated embeddings, graphs and score caches, trained three short PPO runs and evaluated the saved checkpoints.
- A full replay of the frozen 500-question holdout matched all 4,000 saved retrieval traces across eight methods and seeds. The comparison covered anchors, actions, evidence, context, termination and deterministic metrics.
- An independent scikit-learn and pandas audit matched per-question precision, recall and F1 and the method-level means for the 4,000 reference traces.
- Stage 9 artifact verification passed for every holdout experiment and the separate official test predictions.

Machine-readable records are in results/reports/stage10. The environment record includes package versions and source hashes. The smoke record includes source hashes, step timings and evaluation counts.

## Reproduce the checks

Run from the project directory after installing the dependencies and preparing the Stage 9 artifacts.

~~~powershell
python -m pip check
python -m pytest -q
python main.py verify-stage9
python scripts/audit_metrics.py
python scripts/record_environment.py
python main.py compare --split holdout --run-dir results/rl/stage7 --include-random --no-generation --output C:/path/to/new-replay
python scripts/check_replay.py --replay C:/path/to/new-replay
~~~

For an isolated rebuild from the local raw data, choose an empty directory outside the project.

~~~powershell
python scripts/smoke_reproduce.py --work-dir C:/path/to/new-scratch --offline --hf-home C:/path/to/hf-cache
~~~

The smoke run uses the pinned embedding model from the local cache and the installed spaCy model. It checks the full pipeline at a small scale. The full research experiment is reproduced using the commands in the main README.

## Scope

The offline rebuild reused the installed Python environment and local model cache. A fresh package installation and network download were not repeated during this verification. The Windows environment snapshot records the packages observed in the evaluation environment, with gdown recorded from the separate acquisition environment.

The replay checks deterministic retrieval results. Timing and generation cache behavior can vary between runs. Exact floating-point results and training trajectories may vary across hardware and library versions. Optional Gemini and local Hugging Face answer providers were tested with local test doubles. They were not used for the reported research results.
