# Stage 9 experiment protocol

The labeled holdout contains 500 questions sampled from unused official MuSiQue answerable development data. Sampling is proportional by hop count and excludes the existing train, development and test sample IDs. The split and source hashes are recorded in data/processed/holdout-manifest.json. Existing sample files and Stage 7 checkpoints are preserved.

The frozen plan is in results/experiments/stage9. The training plan uses seeds 42, 123 and 2026, the Stage 7 training budget and the same development-based checkpoint selection. Reward ablations change the reward variant at four expansions. Budget sensitivity retrains the full reward at one, two and six expansions and reuses the Stage 7 four-expansion runs. The selection objective remains evidence F1 minus 0.02 times expansions.

The holdout is used only for evaluation. The separately sampled official test set has no gold labels, so its outputs contain predictions and efficiency measurements. The extractive answer provider is a debugging baseline. Paired bootstrap intervals resample questions after averaging the three PPO seeds per question. Seed standard deviations are reported separately.

## Commands

For a fresh workspace with the Stage 7 artifacts, prepare the holdout once and build its inference artifacts.

~~~powershell
python main.py prepare-holdout --size 500 --seed 20261229
python main.py embed --split holdout
python main.py build-graph --split holdout
python main.py cache-scores --split holdout
python main.py freeze-stage9
python main.py train-stage9
python main.py evaluate-stage9
python main.py report-stage9
python main.py verify-stage9
python -m pytest -q
~~~

The embedding model may use the existing local model cache. Set HF_HOME to that cache and HF_HUB_OFFLINE to 1 for offline execution when the pinned model is already present. Training uses CPU and can take a substantial amount of time.

Training and evaluation commands reuse completed matching jobs. An incomplete job or a changed plan causes an error so that partial results cannot silently replace the frozen experiment. Use a new directory for a separate experiment. Report generation requires an empty output directory.

## Outputs

- results/rl/stage9 contains per-job training logs, validation summaries and curves.
- checkpoints/stage9 contains the trained policies for the additional jobs.
- results/evaluation/stage9/holdout contains per-question traces and metrics for each experiment.
- results/evaluation/stage9/test/base-full/predictions contains one JSONL prediction file per method and PPO seed.
- results/reports/stage9 contains comparison tables, paired intervals, coverage and stopping diagnostics, and figures.

The verification command checks split hashes, checkpoint hashes, question alignment, context budgets, evidence-score arithmetic and official prediction exports. It writes verification.json alongside the report.

The graph is built separately from each split's unlabeled candidate text. Shared paragraphs can occur across splits, as is common in MuSiQue. Graph communities and entity degrees therefore depend on the split's candidate corpus. All methods in an evaluation share the same graph and candidate set.
