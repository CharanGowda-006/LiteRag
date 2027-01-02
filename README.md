# RL-controlled adaptive graph retrieval

This project learns when to expand a knowledge graph and when to stop. It evaluates evidence retrieval quality alongside retrieval cost on MuSiQue-Ans. The implementation runs on CPU and keeps annotations separate from policy observations.

## Results

The frozen, labeled holdout contains 500 unused official development questions. Across three PPO seeds, evidence F1 was 0.5327 ± 0.0018 and mean expansions were 0.3340. Never-expand scored 0.5103 F1 with zero expansions. Always-expand reached 0.7848 recall at 2.7400 expansions per question, compared with PPO recall of 0.6272.

The cost-adjusted objective was 0.5260 for PPO and 0.5103 for never-expand. The paired difference was 0.0158 with a 95% question-bootstrap interval of [0.0083, 0.0232]. This objective uses a fixed penalty of 0.02 per expansion. The token-cost reward variant had the highest observed objective among the reward variants. The holdout was not used to choose a replacement policy.

See the [experiment report](results/reports/stage9/report.md), [figures](results/reports/stage9/figures), [verification results](results/reports/stage9/verification.json) and [Stage 9 protocol](docs/stage9_protocol.md). The official test sample contains 500 questions without gold labels. Its predictions and efficiency statistics are exported separately.

## Architecture

1. **Preprocess.** Normalize candidate paragraphs, assign stable IDs, retain original indices and separate gold annotations.
2. **Select anchors.** Combine within-question normalized MiniLM cosine, BM25 and graph-community signals. Dense-only uses cosine ranking.
3. **Expand.** Search a candidate-restricted graph frontier using paragraph relations and shared entities. Hub filtering, semantic thresholds, depth and expansion budget constrain traversal.
4. **Decide.** A CPU PPO policy observes retrieval and graph features and chooses EXPAND or STOP. Each expansion retrieves one paragraph.
5. **Evaluate.** Score evidence, cost, answer quality and actions. Build a shared bounded context and prompt for optional answer generation.

The graph contains paragraph membership, entity co-occurrence, shared-entity and semantic relations. Louvain communities are computed from the entity graph. Each split is constructed from its own unlabeled candidate text. Paragraphs may recur across questions and splits, as is common in MuSiQue. Graph communities and entity degrees depend on the split's candidate corpus. All methods within an evaluation share the same graph.

The default training reward uses F-beta potential shaping, terminal evidence quality and sufficiency, and costs for operations, paragraphs, irrelevant additions, tokens and graph traversal. The absorbing terminal potential is zero. The four reward variants and their coefficients are defined in [configs/rl.yaml](configs/rl.yaml).

## Setup

Use Python 3.11 from the project directory. The following commands use PowerShell.

~~~powershell
python -m venv .venv
./.venv/Scripts/Activate.ps1
python -m pip install --upgrade pip
python -m pip install "torch>=2.8,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m pip check
python -m pytest -q
~~~

The recorded run used Windows, Python 3.11.6, CPU PyTorch 2.15.0, spaCy model 3.8.0 and the versions in [requirements-verified-win-py311.txt](requirements-verified-win-py311.txt). That file is an environment snapshot, including transitive packages and a pinned spaCy model wheel. It is platform-specific. Exact installation may require matching wheels and the CPU PyTorch index. The main requirements file gives compatible version ranges for other environments.

The pinned sentence-transformer revision is in [configs/retrieval.yaml](configs/retrieval.yaml). First-time model setup and dataset acquisition require network access. Cached models can be used offline. The optional Gemini provider requires installation of the packages in requirements-optional.txt and the GEMINI_API_KEY environment variable. It sends the question and retrieved context to the provider and may incur charges. The default extractive provider makes no API calls.

## Reproduce the full experiment

Run these commands in a fresh project workspace. Preprocessing writes the configured sample files. Existing training and evaluation run directories are protected against accidental overwrites.

~~~powershell
python main.py download
python main.py inspect
python main.py preprocess
python main.py embed --split all
python main.py build-graph --split all
python main.py cache-scores --split all
python main.py train-seeds --run-name stage7 --seeds 42 123 2026
python main.py compare --run-dir results/rl/stage7 --split dev --output results/evaluation/dev-comparison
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

Use python main.py download --archive PATH for an existing official archive. The official [MuSiQue repository](https://github.com/StonyBrookNLP/musique) provides the dataset under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only answerable splits are extracted.

The default samples contain 1,200 training, 300 development and 500 official test questions. The separate labeled holdout is sampled from unused official development questions, stratified by hop count and checked for ID overlap. Its hashes and exclusion set are frozen before evaluation. No holdout labels are used for training, checkpoint selection or tuning.

Stage 7 trains each seed for 20,000 requested steps, rounded to complete PPO rollouts. Stage 9 trains three additional reward variants and the full reward at budgets 1, 2 and 6 for each seed. The budget-4 full-reward policies are reused from Stage 7. The full experiment can take considerable CPU time and disk space.

## Small reproducibility check

With the official raw JSONL files already present, run an isolated smoke pipeline using a new scratch directory outside the project.

~~~powershell
python scripts/smoke_reproduce.py --work-dir C:/path/to/new-scratch --offline --hf-home C:/path/to/hf-cache
~~~

The script copies code and configurations into the scratch directory, preprocesses small samples, builds embeddings and graphs, trains three short PPO runs, evaluates dev, holdout and unlabeled test, and checks checkpoint replay. It writes per-step logs and smoke-verification.json. Offline mode requires the pinned embedding model to be cached and the spaCy model to be installed. Omit --offline if model downloads are permitted. This smoke check does not reproduce the full research results.

The recorded verification also replayed all 4,000 holdout traces and independently checked evidence metrics using scikit-learn and pandas. See [Stage 10 verification](docs/stage10_verification.md) and the [verification records](results/reports/stage10).

## Evaluation and interpretation

The five main strategies are dense-only, never-expand, always-expand, heuristic-adaptive and PPO. The random policy is an additional control. All expanding methods use the same budget within a comparison.

Precision@K, recall@K, F1@K, MRR@K and NDCG@K use the ranked prefix. Full-set precision, recall and F1 include expansion results. K is the initial anchor count, so prefix metrics may remain unchanged as expansion improves full-set recall. Token counts are regex estimates. Retrieval latency excludes offline construction.

The primary cost-adjusted objective is full-set evidence F1 minus 0.02 times expansions. Answer EM and token F1 use normalized answers and aliases. The default extractive generator is a debugging heuristic. Optional local Hugging Face and Gemini providers share the prompt and context builder. Gemini prices must be configured to estimate API cost. See [Stage 8 evaluation](docs/stage8_evaluation.md) for metric definitions and provider settings.

Paired intervals resample questions after averaging PPO seed scores per question. Seed standard deviations are reported separately. Intervals are unadjusted for multiple comparisons. The official test lacks answer and support labels, so quality metrics are unavailable for it.

## Commands and configuration

| Command | Purpose |
| --- | --- |
| download, inspect, preprocess | Acquire and prepare MuSiQue samples |
| embed, build-graph, cache-scores | Build reusable inference artifacts |
| anchors, retrieve, evaluate-baselines | Inspect and compare non-RL retrieval |
| tune-retrieval, tune-heuristic | Development-only recommendations |
| diagnose, diagnose-sweep | Analyze coverage and graph connectivity |
| check-env, train-rl, train-seeds | Check transitions and train PPO |
| evaluate-rl, analyze-validation | Recheck and inspect dev checkpoints |
| compare | Unified evaluation on dev, holdout or official test |
| prepare-holdout, freeze-stage9, train-stage9 | Freeze and train the experiment plan |
| evaluate-stage9, report-stage9, verify-stage9 | Evaluate, report and verify saved results |

Run python main.py COMMAND --help for arguments. Configuration files live in configs/. Global --config, --graph-config and --rl-config overrides appear before the command. The earlier graph settings are preserved in configs/graph_stage4.yaml.

## Project layout

~~~text
configs/                 Dataset, graph, retrieval, RL and experiment settings
src/data/                Parsing, sampling and holdout construction
src/retrieval/           Embeddings, hybrid anchors and baselines
src/graph/               Entity extraction, graph construction and frontier
src/rl/                  Gymnasium environment, rewards, PPO and validation
src/generation/          Context, prompts and answer providers
src/evaluation/          Metrics, paired bootstrap and unified evaluation
src/experiments/         Stage 9 orchestration, reporting and verification
scripts/                 Isolated reproduction smoke check
tests/                   Unit and integration tests
docs/                    Protocols and earlier findings
data/, embeddings/       Local source data and cached vectors
graphs/, checkpoints/    Trusted graph artifacts and PPO checkpoints
results/                 Manifests, traces, reports and figures
~~~

Generated data and results are excluded by .gitignore. Preserve experiment manifests, input hashes, checkpoints and model revisions when moving a run. Graph pickles and PPO checkpoints should be loaded only from trusted sources. For Windows, FAISS scores are computed in a separate process to avoid OpenMP conflicts with PyTorch.

## Limitations

- The labeled holdout comes from official development data. It is a local evaluation split and does not provide official test scores.
- The official test predictions cover the configured 500-question sample.
- Extractive answer scores are debugging results. Local and Gemini providers were checked with test doubles during implementation and were not used for the reported experiments.
- The objective depends on the chosen expansion penalty. Always-expand recovers more evidence at greater cost.
- STOP sufficiency accuracy and eligible frontier counts describe immediate opportunities. They do not measure the value of a longer continuation.

Earlier measurements are documented in [Stage 4 findings](docs/stage4_findings.md), [Stage 7 findings](docs/stage7_findings.md) and the [development history](docs/development-history.md).

## Local research dashboard

The FastAPI console runs the existing retrieval code on CPU. It reads local artifacts and never downloads models, trains policies or changes research outputs on startup. The supplied source archive contains no generated datasets, embeddings, graphs, checkpoints or reports. Prepare these once before the live demonstration. The overview and recorded summary remain available without them.

### Windows 11 / PowerShell

Run from the repository root using Python 3.11.

~~~powershell
python -m venv .venv
./.venv/Scripts/Activate.ps1
python -m pip install --upgrade pip
python -m pip install "torch>=2.8,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install -r requirements-web-test.txt
python -m spacy download en_core_web_sm
python -m pytest -q
python -m uvicorn webapp.app:app --host 127.0.0.1 --port 8000
~~~

Open http://127.0.0.1:8000. Add `--reload` for development. The console works locally without a cloud service or Ollama. Initial package installation, model acquisition and dataset download need network access. Cached artifacts can be used offline.

### Prepare live retrieval

In a fresh workspace with no existing research outputs, run the following manually. These commands create local research artifacts. Review the repository instructions before running them against an existing workspace.

~~~powershell
python main.py download
python main.py preprocess
python main.py embed --split dev
python main.py build-graph --split dev
python main.py cache-scores --split dev
~~~

Choose **dev** in the demo. Repeat the last three commands for other splits as needed. The pinned MiniLM model is downloaded by the explicit embed command if it is not cached. Windows inference uses the project's separate-process score cache to avoid loading FAISS alongside PyTorch. Graphs and embedding metadata are checked on load. System Status reports file presence and does not certify artifact integrity.

### PPO

PPO requires a genuine, trusted Stable-Baselines3 checkpoint trained with the matching project configuration. Copy its ZIP into the repository's `checkpoints/` directory, preserving its provenance. Refresh System Status and select it in the demo. The adapter loads it on CPU and executes deterministic policy decisions in GraphRetrievalEnv. The default configuration in configs/rl.yaml defines the observation and budget. A checkpoint trained with different settings requires matching configuration before use. Never load untrusted pickle graphs or checkpoint archives.

To reproduce training separately, follow the original experiment commands above. Training is never initiated by the website. The provided ZIP does not include a trained checkpoint or Stage 9 reports.

### Data and metrics

The comparison page reads results/reports/stage9/comparison-by-hop.csv when present. Otherwise it displays only the values recorded in this README. Missing metrics remain blank. Session comparisons run each strategy for the selected question and report measured local latency. Evidence F1 measures supporting paragraph overlap and does not measure answer accuracy. Official test questions lack gold labels and therefore show no quality scores.

### Tests

~~~powershell
python -m pytest -q
node --check webapp/static/app.js
~~~

Node is optional and only needed for the JavaScript syntax check. Web API tests use synthetic fixtures isolated from research data.

## Verification notes

The Windows Python 3.11 test run passed 42 tests with 3 skipped. The dashboard was also checked in a browser using an isolated MuSiQue development question, the pinned MiniLM model, the spaCy 3.8 English model, and the project's graph and score-cache builders. Never-expand and always-expand runs, graph selection, responsive navigation and browser console output were checked. The isolated test artifacts are not included in this source archive. PPO inference requires a separately supplied trained checkpoint and was not verified with a trained policy in this archive.
