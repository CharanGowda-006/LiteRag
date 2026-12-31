# Stage 7 findings

## Training and validation

Three CPU PPO runs used seeds 42, 123 and 2026. Each requested 20,000 steps and completed 20,224 because PPO finishes whole rollouts. Training used the 1,200-question training sample. Checkpoints were selected on all 300 development questions by mean evidence F1 minus 0.02 times mean expansions.

| Seed | Best step | Dev F1 | Recall | Precision | Expansions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 20,224 | 0.5101 | 0.6144 | 0.4557 | 0.3800 |
| 123 | 8,192 | 0.5033 | 0.6036 | 0.4516 | 0.3533 |
| 2026 | 20,224 | 0.5058 | 0.6067 | 0.4536 | 0.3600 |
| Mean ± sample SD | | 0.5064 ± 0.0035 | 0.6082 ± 0.0056 | 0.4536 ± 0.0020 | 0.3644 ± 0.0139 |

The best checkpoint for seed 123 was earlier than its final checkpoint. Both were saved. Revalidation of the saved best checkpoint reproduced its dev metrics.

## Development baselines

These runs use the same relaxed graph settings and 300 questions.

| Mode | F1 | Recall | Expansions |
| --- | ---: | ---: | ---: |
| Dense only | 0.4900 | 0.5461 | 0.0000 |
| Never expand | 0.4805 | 0.5364 | 0.0000 |
| Always expand | 0.4885 | 0.7867 | 2.8700 |
| Heuristic adaptive | 0.4782 | 0.6908 | 1.9467 |
| Random, seed 42 | 0.4935 | 0.6272 | 0.8233 |
| PPO, selected checkpoint mean | 0.5064 | 0.6082 | 0.3644 |

PPO had higher dev F1 than these baseline runs, with fewer expansions than always-expand and random. Its recall was lower than both. Checkpoint selection used dev, so these results cannot establish held-out improvement or statistical significance.

## Policy diagnostics

Across selected checkpoints, the mean immediate STOP fraction was 0.6533. Of explicit STOP decisions, 0.6691 had an eligible supporting paragraph somewhere in the frontier, and 0.2579 had one at the top. These fractions suggest that frontier ranking and stopping decisions merit further investigation. They do not measure the value of a multi-step continuation.

The mean fraction of expansions adding support was 0.4842. Among initially incomplete questions, 0.2051 recovered any missing support and 0.1498 recovered all missing support. Stop sufficiency accuracy counts explicit STOPs with all support present and was 0.2040. Forced endings are excluded from that measure.

## Reproduce

~~~powershell
python main.py train-seeds --run-name stage7-replication --seeds 42 123 2026
python main.py evaluate-rl --run-dir results/rl/stage7/seed-123 --output results/rl/stage7/seed-123/recheck
python main.py analyze-validation --run-dir results/rl/stage7 --with-frontier
~~~

The experiment directory contains per-seed logs, selected and final validation traces, aggregated metrics, policy diagnostics and a training/validation plot. Checkpoints are under checkpoints/stage7. Test examples were excluded from training and checkpoint selection.
