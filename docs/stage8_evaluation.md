# Stage 8 evaluation

The compare command evaluates dense-only, never-expand, always-expand, heuristic-adaptive and each selected PPO checkpoint on the same questions. The optional random baseline uses a deterministic per-question seed. The runner reads the retrieval, graph and RL settings from the completed training experiment and checks the development artifact hashes and seed manifests. All expanding methods share the trained expansion budget.

## Run

~~~powershell
python main.py compare --run-dir results/rl/stage7 --split dev --output results/evaluation/dev-comparison
python main.py compare --run-dir results/rl/stage7 --split dev --limit 40 --sample-seed 42 --include-random --output results/evaluation/dev-smoke
python main.py compare --run-dir results/rl/stage7 --split dev --no-generation --output results/evaluation/dev-retrieval
~~~

Use a new or empty output directory for each run. Without a sample seed, a limited run uses the first N records. A seeded run samples N questions uniformly without replacement. Use --seeds to select checkpoint seeds and --checkpoint-root to locate copied seed directories. The default checkpoint selection is best_policy.zip for each seed.

## Answer generation

The default extractive provider is a lightweight debugging heuristic. Its answer scores should not be interpreted as the performance of a trained language model. All methods use the same prompt, context budget and provider.

The optional local provider uses the Hugging Face model configured in configs/evaluation.yaml. It may download model files on first use. Set a model revision in the configuration for reproducible runs.

~~~powershell
python main.py compare --split dev --provider local-hf --output results/evaluation/dev-local
~~~

The optional Gemini provider requires the packages in requirements-optional.txt and the GEMINI_API_KEY environment variable. Invoking it sends the question and retrieved context to the provider and can incur charges. Configure input_cost_per_million and output_cost_per_million in an evaluation YAML file to estimate costs. Unconfigured prices remain unknown. Use --evaluation-config to select that file.

Generation results are cached by provider, settings and prompt. Estimated cost represents the uncached request, while actual_api_cost is zero on a cache hit. Generation time includes the cache lookup on hits. original_generation_seconds preserves the first request's elapsed time. Local inference and the extractive provider have zero API cost.

## Metrics and traces

The context builder ranks retrieved paragraphs by semantic similarity, includes source IDs and eligible shared-entity relationships, and enforces the configured regex-token budget. The context in each trace is the exact text passed to the prompt. Retrieval token counts and context token counts are estimates, except for provider usage counts where available.

Precision@K uses K as its denominator even when fewer than K paragraphs are returned. Recall@K, F1@K, MRR@K and binary NDCG@K use the ranked prefix. Precision, recall and F1 without the suffix use all retrieved paragraphs. K is the initial anchor count, so expansion can improve full-set metrics without changing the prefix metrics.

Answer EM and token F1 use lowercase, punctuation and article normalization and take the best match over answer aliases. Answer-in-retrieved-context checks the complete retrieved text. Answer-in-supplied-context checks the budgeted prompt context. Both use normalized whole-phrase matching.

Recovery is recorded for any missing supporting paragraph and for all missing supporting paragraphs. recovered_all is averaged across all questions. recovery_given_initial_miss divides the number of complete recoveries by the number of questions with incomplete initial anchors. Expansion success is the fraction of EXPAND decisions that add a supporting paragraph. STOP accuracy is the fraction of explicit STOP decisions made with all supporting evidence present. Forced budget and frontier termination do not count as STOP decisions. Reward components are replayed after retrieval using the same reward configuration for all methods.

Retrieval latency includes online anchor selection and policy execution. Graph time measures frontier traversal, including initial discovery. Policy preparation caches are disabled during comparison to make timing conditions more comparable. Offline embedding and graph construction are excluded. Timing remains sensitive to hardware, process warmup and execution order.

Each run writes manifest.json, traces.jsonl, summary.csv, summary.json, ppo-seed-variation.json and paired-bootstrap CSV and JSON files when comparisons are available. Summaries include overall and per-hop rows. Bootstrap intervals resample aligned questions after averaging PPO scores across seeds per question. Seed variation is reported separately using sample standard deviation across seed-level means.

The official MuSiQue test split lacks supporting and answer labels in this project. Its comparison can report predictions and efficiency, with gold-dependent metrics and paired comparisons omitted. A labeled held-out evaluation protocol remains to be agreed before reporting final quality estimates.

## Verification

The Stage 8 smoke run used 40 seeded dev questions, including 27 two-hop, 10 three-hop and 3 four-hop questions. It produced 320 traces across eight methods and seeds. PPO evidence and expansion counts matched the Stage 7 saved validation traces for all 120 seed-question pairs. The extractive provider was used. The optional providers were checked with local test doubles and no external requests.
