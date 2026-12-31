# Historical stage notes

This archive preserves earlier development notes. The main README contains the current setup and reproduction instructions.

# RL-controlled adaptive graph retrieval

## Stage 1 — MuSiQue-Ans ingestion

This stage implements acquisition, inspection and reproducible stratified sampling. Later sections describe retrieval, graphs and PPO. Unified evaluation remains for a later stage.

### Setup

Use Python 3.11 from the project directory.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python main.py download
.\.venv\Scripts\python main.py inspect
.\.venv\Scripts\python main.py preprocess
.\.venv\Scripts\python -m pytest -q
~~~

The download uses the archive linked by the [official MuSiQue repository](https://github.com/StonyBrookNLP/musique). MuSiQue is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). To use an already downloaded archive, run `python main.py download --archive PATH`. Only the three MuSiQue-Ans JSONL splits are extracted. Existing files are retained unless `--force` is given.

### Configuration and output

Edit `configs/dataset.yaml` for paths, seed and split sizes. Paths are relative to the project root. Supply an alternate file with `python main.py --config PATH preprocess`. For one run, override sizes and seed with `python main.py preprocess --train-size 1200 --dev-size 300 --test-size 500 --seed 42`.

The inspection report is written to `data/processed/inspection.json`. The manifest records sample counts, hop distributions and SHA-256 checksums. Each split has an `inputs.jsonl` file and a separate `labels.jsonl` file in `data/processed/samples`.

Input records contain only the question ID, question and candidate paragraphs. Paragraph IDs are SHA-256 hashes of normalized titles and text. Duplicate paragraphs within a question retain all original indices. The labels file contains answer annotations, supporting IDs, index mappings and decompositions when available. Later inference code must use only input records and must not derive features from the question ID, which encodes hop depth in the official data.

Sampling is proportional by hop depth, deterministic with the configured seed and performed independently within each official split. The code streams source files rather than retaining all paragraph text in memory.

### Observed official data

| Split | Questions | 2-hop | 3-hop | 4-hop | Gold labels |
| --- | ---: | ---: | ---: | ---: | --- |
| Train | 19,938 | 14,376 | 4,387 | 1,175 | Available |
| Dev | 2,417 | 1,252 | 760 | 405 | Available |
| Test | 2,459 | 1,271 | 763 | 425 | Unavailable |

The official test JSONL omits answers and support annotations. Its hop count is read from the question ID for sampling only. Test label fields remain null and `has_gold` is false. Evidence and answer metrics cannot be calculated for that split without independently authorized gold labels.

For a labeled local evaluation, one option is to reserve a disjoint subset of official dev for testing and use the remainder for validation. Another is to retain the official test for predictions and use the official evaluation service where available. The local holdout requires approval before changing the requested split protocol. No alternative split is created automatically.

### Verification

The stage has been run against the official archive with the default sizes. Unit tests cover parsing, deduplication, annotation separation, unlabeled test records, deterministic stratification and local archive extraction. Generated data are excluded from version control.

## Stage 2 — Hybrid retrieval and offline graphs

Install the English spaCy model after installing requirements.

~~~powershell
python -m spacy download en_core_web_sm
python main.py embed
python main.py build-graph
python main.py anchors --split dev --limit 3
python main.py tune-retrieval --budget 4 --cost 0.02
python -m pytest -q
~~~

The first embedding run downloads sentence-transformers/all-MiniLM-L6-v2. CPU is the default. The embedding command caches normalized paragraph and question vectors separately for each split. The graph command uses those vectors and spaCy NER to build three independent NetworkX graphs from the sampled input files. Both commands accept --split train, dev, test or all and --force. Graphs and embeddings are invalidated when their source inputs change. The model revision is pinned to the revision used for the generated caches.

Graph nodes represent paragraphs and entities. Membership, co-occurrence, shared-entity and semantic edges retain their relation weights. Louvain communities are computed on the entity co-occurrence graph. Query entity communities provide a third anchor signal alongside cosine similarity and BM25. Scores are min-max normalized within each question before weighting. The anchor output includes raw scores, normalized components and paragraph entities.

The frontier only admits the current question's candidates, filters high-degree entities, and applies a confidence-dependent semantic threshold. Each expansion retrieves one paragraph and exposes neighbors up to the depth limit. Graph traversal statistics are available for later policies.

Settings in configs/retrieval.yaml and configs/graph.yaml are initial values. The tuning command evaluates the configured grids on labeled dev only. It writes recommendations to results/tuning/dev.json without changing the configurations. It selects anchor weights by mean evidence F1 at K, then selects threshold settings by final evidence F1 minus the configured expansion cost under a fixed budget. Review and record chosen settings before testing.

Graph pickle files are intended for trusted local artifacts generated by this project. Stage 3 will implement and validate the complete non-RL retrieval modes.

### Stage 2 verification

All three split embeddings and graphs were built. Each graph was loaded and exercised with candidate-restricted retrieval. All nine tests passed in the isolated environment, including the FAISS and BM25 test. The spaCy English model used was en_core_web_sm 3.8.0.

The dev-only grid search ran on 300 questions. Its best anchor weights were 0.55 semantic, 0.30 lexical and 0.15 community, with mean anchor F1 of 0.4805. Under the configured cost of 0.02 per expansion, the best threshold pair in the grid was 0.40/0.85 and made zero expansions. This is a tuning result, and the recommendation has not been applied automatically. The full report is in results/tuning/dev.json. Stage 4 diagnostics should investigate retrieval saturation and frontier filtering before interpreting this result.

## Stage 3 — Non-RL baselines

The four fixed and adaptive retrieval modes share the candidate set, cached embeddings and initial top-K budget. Dense-only ranks by cosine. Never-expand stops after hybrid anchors. Always-expand takes the highest-ranked eligible frontier paragraph until the budget or frontier is exhausted. Heuristic-adaptive also stops when context confidence is sufficient or frontier relevance is too low.

Heuristic confidence blends the mean of the strongest semantic matches with the fraction of non-stopword query tokens present in the current context. All coefficients, thresholds, the random-policy probability and the expansion budget are configurable in configs/baselines.yaml. The optional random policy uses a deterministic per-question random seed.

~~~powershell
python main.py retrieve --mode always_expand --split dev
python main.py retrieve --mode heuristic_adaptive --split dev --max-expansions 2
python main.py evaluate-baselines --split dev --include-random
python main.py evaluate-baselines --split dev --modes dense_only never_expand
python main.py tune-heuristic
python -m pytest -q
~~~

Use --question-id to inspect a specific question. Evaluation also accepts --top-k, --max-expansions, --limit, --run-name and --output. The default run writes summary.csv, traces.jsonl and manifest.json to results/baselines/stage3/dev. Each trace records anchors, actions, stop reasons, original paragraph indices, timings and metrics. Labels are joined only in the evaluator. Unlabeled splits produce efficiency statistics without gold metrics.

The default budget is three anchors plus at most four additional paragraphs for expanding modes. Precision, recall, F1, MRR and NDCG at K use the ranked prefix. Retrieved F1 and recall use the entire evidence set. Answer-in-context uses a case-insensitive substring match against answer aliases. Token counts are regex-based estimates. Retrieval timing excludes offline model and graph construction.

### Stage 3 development results

The run used all 300 dev questions and the checked-in settings.

| Mode | Retrieved F1 | Retrieved recall | Mean expansions |
| --- | ---: | ---: | ---: |
| Dense only | 0.4900 | 0.5461 | 0.0000 |
| Never expand | 0.4805 | 0.5364 | 0.0000 |
| Always expand | 0.4811 | 0.5406 | 0.0767 |
| Heuristic adaptive | 0.4801 | 0.5389 | 0.0567 |
| Random | 0.4804 | 0.5372 | 0.0233 |

Always-expand exhausted its eligible frontier on 299 of 300 questions. This limits the opportunity for adaptive decisions under the current graph and thresholds. Stage 4 will examine connectivity, filtering and initial evidence coverage. These development measurements do not establish a held-out result.

The heuristic grid search is dev-only and writes its recommendation to results/tuning/heuristic-dev.json. It does not change the checked-in settings. All 12 tests passed, and the saved run contains 1,500 traces with matching hybrid anchors across policies.

## Stage 4 — Coverage and connectivity diagnostics

~~~powershell
python main.py diagnose --split dev
python main.py diagnose-sweep
python -m pytest -q
~~~

The diagnostic runner compares dense and hybrid anchors, measures candidate-restricted connectivity before and after hub, semantic and depth filtering, and compares greedy expansion with a bounded gold-aware planning oracle. It writes per-question CSV and JSONL, grouped summaries and plots. Gold-aware analysis is restricted to train and dev.

The sweep evaluates threshold and hub settings on dev without changing the active configuration. The default semantic filter left only 3 of 390 missing hybrid supporting paragraphs reachable. A relaxed setting exposed substantially more evidence, with a precision and cost trade-off. See [Stage 4 findings](stage4_findings.md) for measurements and the proposed setting for Stage 5.

RL behavior, reward imbalance and training adequacy remain unmeasured until the environment and PPO stages.

## Stage 5 — Gymnasium environment

The approved relaxed frontier settings are active in configs/graph.yaml. The Stage 4 configuration is preserved in configs/graph_stage4.yaml. To reproduce earlier baseline or diagnostic results, pass --graph-config configs/graph_stage4.yaml before the command. These runtime settings reuse the existing offline graphs.

~~~powershell
python main.py check-env --split dev --episodes 50
python -m pytest -q
~~~

The environment has two actions, STOP (0) and EXPAND (1). Each expansion retrieves one eligible paragraph. The episode ends on STOP, budget exhaustion or an empty frontier. A requested expansion with no available work terminates safely. A reset can select a question by passing options with question_id, or sample one using the Gymnasium seed.

The 14 default observations are normalized to [0, 1]. They cover anchor and frontier similarity, frontier size, local graph density, community and query-entity overlap, context tokens, depth, expansion count, confidence and remaining budget. The feature list is configurable in configs/rl.yaml. Optional registered features and a configurable prefix of the query embedding can be included. Observations never include gold answers, support labels or decompositions.

The environment accepts inference-only input records and rejects additional annotation fields. It caches anchor preparation within a configurable LRU limit. Its default reward is zero for transition testing. A training-only reward callback can look up annotations separately and return a scalar or a scalar with logged components.

The check-env command runs Gymnasium's checker and compares STOP-only and EXPAND-only trajectories with the corresponding baseline policies. It writes a JSON check report under results/environment.

## Stage 6 — PPO and reward shaping

The CPU PPO implementation uses Stable-Baselines3 with configurable MLP layers, rollout length, batch size, learning rate, entropy, discount and clipping. Training uses only the official training sample. The reward object receives support IDs separately from the inference-only environment observations.

The potential is F-beta over retrieved and gold supporting paragraphs. Nonterminal shaping is gamma times the next potential minus the current potential. The absorbing terminal state has zero potential. A separate terminal reward pays for final evidence quality and complete support coverage. Expansion cost includes operations, added paragraphs, irrelevant paragraphs, estimated tokens and graph edges examined.

The four reward variants are evidence_only, expansion_penalty, token_cost and full. All retain terminal quality and sufficiency rewards. Coefficients, discount and variant are configured in configs/rl.yaml.

~~~powershell
python main.py cache-scores --split all
python main.py train-rl --run-name stage6-smoke --timesteps 64 --rollout-steps 32 --batch-size 16 --checkpoint-frequency 16 --seed 42
python -m pytest -q
~~~

Choose a new run name when repeating training. Logs and configuration go to results/rl/<run-name>/seed-<seed>. Checkpoints go to checkpoints/<run-name>/seed-<seed>. The logs include per-step reward components, episode returns and lengths, action frequencies, expansion counts and SB3 rollout statistics. The final policy is saved as policy.zip.

Exact FAISS scores are cached in a separate process to avoid a Windows OpenMP conflict with PyTorch. The training command creates the training cache automatically. Policy evaluation should open the corresponding score cache through EmbeddingStore. Install a CPU PyTorch build for CPU-only environments before installing requirements.

The Stage 6 smoke run completed 64 steps, saved checkpoints and passed checkpoint inference. All 27 tests passed. Full multi-seed training and validation are reserved for Stage 7.

## Stage 7 — Multi-seed training and validation

~~~powershell
python main.py train-seeds --run-name stage7-replication --seeds 42 123 2026
python main.py evaluate-rl --run-dir results/rl/stage7/seed-123 --output results/rl/stage7/seed-123/recheck
python main.py analyze-validation --run-dir results/rl/stage7 --with-frontier
~~~

The default training budget is 20,000 steps per seed, rounded up to a complete PPO rollout. Periodic dev evaluation selects the checkpoint with the highest evidence F1 minus the configured expansion cost. The final checkpoint is retained for comparison. Evaluation uses deterministic policy actions and the same dev sample for every seed.

The saved run includes training curves, validation metrics by hop count, per-question traces and policy diagnostics. See [Stage 7 findings](stage7_findings.md) for the observed results and limitations. Test data is excluded from training and selection.

## Stage 8 unified evaluation

~~~powershell
python main.py compare --run-dir results/rl/stage7 --split dev --output results/evaluation/dev-comparison
python -m pytest -q
~~~

The comparison uses shared retrieval artifacts, context construction and answer generation. It writes per-question traces, hop-level summaries, seed variation and paired bootstrap intervals. The default extractive generator is intended for debugging. See [Stage 8 evaluation](stage8_evaluation.md) for provider setup, metric definitions and the unlabeled test limitation.

## Stage 9 experiments

~~~powershell
python main.py freeze-stage9
python main.py train-stage9
python main.py evaluate-stage9
python main.py report-stage9
python main.py verify-stage9
~~~

The frozen 500-question labeled holdout is disjoint from the existing samples. Three seeds were used for the reward ablations and independently trained expansion budgets. The separately sampled official test outputs contain predictions and efficiency measurements. See the [experiment report](results/reports/stage9/report.md) and [Stage 9 protocol](stage9_protocol.md) for results, limitations and reproduction commands.
