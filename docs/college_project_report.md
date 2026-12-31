# RL-Controlled Adaptive Graph Retrieval

## College Project Report

**Project:** Adaptive retrieval for multi-hop question answering using reinforcement learning  
**Dataset:** MuSiQue-Ans  
**Implementation:** Python, PyTorch CPU, spaCy, Sentence Transformers, NetworkX, Gymnasium, Stable-Baselines3

---

## 1. Abstract

This project implements an adaptive retrieval system for multi-hop question answering. Standard dense retrieval returns the most semantically similar paragraphs but cannot always collect all paragraphs required to answer a multi-hop question. Graph-based expansion can recover missing evidence, but expanding for every question increases the number of retrieved paragraphs, context size and retrieval cost.

The proposed system combines:

1. Dense and lexical retrieval.
2. Graph-community and entity-based paragraph ranking.
3. Candidate-restricted graph traversal.
4. A reinforcement learning (RL) policy that decides whether to expand or stop.

The policy is trained using Proximal Policy Optimization (PPO). It observes normalized retrieval and graph features, but never receives gold answers or supporting-paragraph annotations. Supporting evidence is used only by the reward and evaluator.

The frozen labeled holdout contains 500 unused official MuSiQue-Ans development questions. Across three PPO seeds, the project achieved 0.5327 mean evidence F1 and 0.3340 mean expansions per question. The 0.02-per-expansion cost-adjusted objective was 0.5260, compared with 0.5103 for never-expand. The paired difference was 0.0158 with a 95% question-bootstrap interval of [0.0083, 0.0232].

---

## 2. Introduction

MuSiQue-Ans questions require reasoning across several paragraphs. A retriever must therefore identify an initial set of relevant paragraphs and determine whether additional evidence is necessary. A fixed strategy cannot be optimal for every question:

- Dense-only retrieval is cheap but may miss supporting paragraphs.
- Never-expand minimizes cost but may stop with incomplete evidence.
- Always-expand usually recovers more evidence but adds irrelevant paragraphs and context cost.
- A heuristic can adapt based on confidence, but it is fixed and is not trained against combined evidence and cost objectives.
- An RL policy can learn question-dependent STOP/EXPAND decisions from retrieval and graph states.

The aim of this project is to learn a retrieval policy that improves evidence quality while controlling expansion cost.

---

## 3. Problem Statement

Given:

- A natural-language question.
- A candidate set of approximately 20 paragraphs.
- The supporting evidence required to answer the question.

The system must:

1. Retrieve an initial set of anchor paragraphs.
2. Evaluate whether the current evidence appears sufficient.
3. Optionally expand into the graph frontier.
4. Return evidence for answer generation.
5. Balance evidence quality against retrieval cost.

The answer and supporting evidence are labels. They are separated from input records and must not become policy observations.

---

## 4. Dataset

The project uses MuSiQue-Ans, an answerable multi-hop question-answering dataset. Candidate paragraphs and gold support labels are processed into separate input and label files.

### 4.1 Official dataset

| Split | Questions | 2-hop | 3-hop | 4-hop | Gold labels |
| --- | ---: | ---: | ---: | ---: | --- |
| Train | 19,938 | 14,376 | 4,387 | 1,175 | Available |
| Development | 2,417 | 1,252 | 760 | 405 | Available |
| Test | 2,459 | 1,271 | 763 | 425 | Unavailable |

### 4.2 Project samples

The default project configuration creates reproducible stratified samples:

| Split | Sampled questions | Labeled |
| --- | ---: | --- |
| Training | 1,200 | Yes |
| Development | 300 | Yes |
| Official test | 500 | No |

The holdout is independent of these samples. It contains 500 unused official development questions, stratified by hop count and checked for overlap with existing samples.

### 4.3 Data separation

Each processed split contains:

- `inputs.jsonl`: question IDs, questions and candidate paragraphs.
- `labels.jsonl`: answers, supporting paragraph IDs, index mappings and decompositions.

Paragraph IDs are stable SHA-256 hashes of normalized title and paragraph text. Input records are used for inference; labels are joined by the evaluator or reward callback.

---

## 5. System Architecture

The pipeline consists of data preparation, anchor retrieval, graph construction, adaptive expansion, answer generation and evaluation.

### 5.1 Preprocessing

The preprocessing stage:

1. Reads official MuSiQue JSONL files.
2. Removes answer-support annotations from inference inputs.
3. Normalizes paragraph titles and text.
4. Assigns stable paragraph IDs.
5. Retains original paragraph indices.
6. Creates stratified deterministic samples.
7. Separates answer and support labels.

### 5.2 Dense and lexical anchor retrieval

The system uses `sentence-transformers/all-MiniLM-L6-v2` to embed question and paragraph text. Dense cosine similarity ranks candidate paragraphs.

BM25 provides a lexical matching signal. The configured hybrid weights are:

| Component | Weight |
| --- | ---: |
| Semantic cosine similarity | 0.55 |
| BM25 lexical similarity | 0.30 |
| Graph-community similarity | 0.15 |

The default anchor count is 3.

### 5.3 Graph construction

The graph is built separately for every split using only its unlabeled candidate text. It contains:

- Paragraph nodes.
- Entity nodes.
- Paragraph-entity membership edges.
- Entity co-occurrence edges.
- Shared-entity paragraph relationships.
- Semantic paragraph edges.
- Louvain entity communities.

The graph uses spaCy `en_core_web_sm` for named-entity extraction. Graph relations are restricted to the question's candidate paragraphs during retrieval.

The graph configuration limits:

- Hub degree.
- Semantic edge threshold.
- Shared-entity threshold.
- Maximum frontier depth.
- Available expansion budget.

### 5.4 Graph expansion

An expanding method examines the eligible frontier around retrieved paragraphs. It can retrieve the highest-ranked eligible paragraph, subject to:

- Candidate restrictions.
- Hub filtering.
- Semantic relevance thresholds.
- Maximum graph depth.
- Maximum expansion count.

Each expansion retrieves exactly one paragraph.

### 5.5 RL environment

The PPO environment is implemented as a Gymnasium environment with two actions:

| Action | Meaning |
| --- | --- |
| 0 | STOP |
| 1 | EXPAND |

An episode ends when:

- The policy chooses STOP.
- The expansion budget is exhausted.
- No eligible frontier paragraph remains.
- An expansion is requested with no available work.

The default policy observation contains 14 normalized features, including:

- Anchor similarity.
- Frontier similarity.
- Frontier size.
- Graph density.
- Community overlap.
- Query/entity overlap.
- Context token estimate.
- Expansion depth.
- Expansion count.
- Remaining budget.
- Retrieval confidence.

Gold answers and supporting IDs are not observations.

### 5.6 PPO policy

Stable-Baselines3 PPO is used on CPU. The policy and value networks are configurable, with default 64-node two-layer MLPs.

Important PPO settings:

| Parameter | Value |
| --- | ---: |
| Seeds | 42, 123, 2026 |
| Training timesteps | 20,000 per seed |
| Rollout steps | 256 |
| Batch size | 64 |
| PPO epochs | 5 |
| Discount factor | 0.99 |
| GAE lambda | 0.95 |
| Clip range | 0.20 |
| Entropy coefficient | 0.01 |

Policy checkpoints are validated on development data. The best checkpoint is selected using evidence F1 minus the configured expansion cost.

### 5.7 Reward function

The reward uses evidence F-beta potential shaping. For a nonterminal transition:

\[
R = \gamma P(s_{t+1}) - P(s_t)
\]

where \(P(s)\) represents evidence quality.

The terminal reward includes:

- Final evidence quality.
- A bonus for complete support recovery.
- Operation cost.
- Cost of adding new paragraphs.
- Cost of irrelevant paragraphs.
- Estimated context-token cost.
- Graph-traversal cost.

The absorbing terminal potential is zero.

Four reward variants are defined:

| Variant | Main property |
| --- | --- |
| `evidence_only` | Prioritizes evidence recovery |
| `expansion_penalty` | Adds an explicit expansion penalty |
| `token_cost` | Adds retrieved/context token cost |
| `full` | Combines evidence, operations, paragraphs, tokens and traversal |

---

## 6. Retrieval Strategies

The evaluation includes fixed, heuristic and learned strategies:

| Strategy | Description |
| --- | --- |
| Dense-only | Uses cosine-similarity anchors and performs no expansion |
| Never-expand | Uses hybrid anchors and stops immediately |
| Always-expand | Expands until the budget or frontier is exhausted |
| Heuristic-adaptive | Stops based on confidence and frontier relevance thresholds |
| Random | Selects expansion decisions deterministically by a seeded random policy |
| PPO | Uses the learned STOP/EXPAND policy |

All methods share the same candidate set, embeddings and graph within an evaluation.

---

## 7. Evaluation Metrics

### 7.1 Evidence metrics

Supporting-paragraph sets are compared against the retrieved evidence set.

- **Precision:** fraction of retrieved paragraphs that are gold supporting evidence.
- **Recall:** fraction of gold supporting evidence that is retrieved.
- **Evidence F1:** harmonic mean of precision and recall.

Prefix metrics use the first K initial anchors. Full-set metrics include all expanded paragraphs.

Additional ranking metrics:

- Precision@K
- Recall@K
- F1@K
- MRR@K
- NDCG@K

### 7.2 Cost-adjusted objective

The primary holdout objective is:

\[
\text{Objective} = \text{Evidence F1} - 0.02 \times \text{Mean Expansions}
\]

This penalty gives a fixed cost for every expansion.

### 7.3 Answer metrics

The extractive debugging answer provider is used for reported results.

- Exact Match (EM): normalized answer exactly matches a gold alias.
- Answer token F1: normalized token-overlap F1 between answer and gold aliases.
- Answer in retrieved context: gold answer occurs in the complete retrieved text.
- Answer in supplied context: gold answer occurs in the bounded prompt context.

Answer normalization removes punctuation, articles and case differences.

The reported answer scores are debugging scores and should not be interpreted as a trained language-model answer generator.

### 7.4 Action and recovery metrics

- **Expansion success:** fraction of EXPAND decisions that add supporting evidence.
- **STOP accuracy:** fraction of explicit STOP decisions after complete evidence is available.
- **Recovered all:** fraction of questions for which every initially missing support is recovered.
- **Recovered any:** fraction of questions for which at least one missing support is recovered.
- **Recovery given initial miss:** complete recovery divided by questions initially missing evidence.

Forced budget exhaustion and empty-frontier termination are not counted as explicit STOP decisions.

### 7.5 Context and cost metrics

- Retrieved paragraphs.
- Retrieved tokens.
- Context tokens.
- Graph edges examined.
- Retrieval latency.
- Graph traversal time.
- Generation time.
- API cost, where applicable.

---

## 8. Experimental Results

### 8.1 Main holdout comparison

The holdout has 500 unused labeled official development questions.

| Method | Objective | Evidence F1 | Precision | Recall | Expansions | Answer F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense-only | 0.4875 | 0.4875 | 0.4560 | 0.5432 | 0.0000 | 0.0797 |
| Never-expand | 0.5103 | 0.5103 | 0.4793 | 0.5657 | 0.0000 | 0.0716 |
| Always-expand | 0.4437 | 0.4985 | 0.3815 | 0.7848 | 2.7400 | 0.0835 |
| Heuristic-adaptive | 0.4564 | 0.4962 | 0.4038 | 0.7108 | 1.9860 | 0.0783 |
| Random | 0.4992 | 0.5122 | 0.4515 | 0.6277 | 0.6460 | 0.0743 |
| PPO mean | **0.5260 ± 0.0016** | **0.5327 ± 0.0018** | **0.4820 ± 0.0017** | **0.6272 ± 0.0035** | **0.3340 ± 0.0216** | 0.0740 ± 0.0012 |

PPO achieved the highest cost-adjusted objective. It used far fewer expansions than always-expand and the heuristic while obtaining higher evidence F1 than all baselines.

### 8.2 Paired comparisons

Paired intervals resample questions after averaging PPO scores across seeds.

| Comparison | Objective difference | 95% interval |
| --- | ---: | --- |
| PPO minus dense-only | 0.0385 | [0.0206, 0.0560] |
| PPO minus never-expand | 0.0158 | [0.0083, 0.0232] |
| PPO minus always-expand | 0.0823 | [0.0666, 0.0983] |
| PPO minus heuristic | 0.0696 | [0.0557, 0.0841] |
| PPO minus random | 0.0268 | [0.0175, 0.0369] |

PPO's objective advantage over never-expand was 0.0158.

### 8.3 Results by hop depth

| Hop depth | PPO evidence F1 | PPO recall | Mean expansions |
| --- | ---: | ---: | ---: |
| 2-hop | 0.5147 ± 0.0001 | 0.6898 ± 0.0011 | 0.3629 ± 0.0039 |
| 3-hop | 0.5964 ± 0.0026 | 0.6221 ± 0.0037 | 0.2208 ± 0.0160 |
| 4-hop | 0.4694 ± 0.0070 | 0.4435 ± 0.0119 | 0.4563 ± 0.0925 |

PPO performed best in the 3-hop subset and had difficulty recovering evidence in 4-hop questions.

### 8.4 Reward ablation

| Reward setting | Objective | Evidence F1 | Recall | Expansions |
| --- | ---: | ---: | ---: | ---: |
| Evidence-only | 0.5237 ± 0.0030 | 0.5385 ± 0.0022 | 0.6714 ± 0.0098 | 0.7373 ± 0.0952 |
| Expansion-penalty | 0.5292 ± 0.0003 | 0.5390 ± 0.0005 | 0.6491 ± 0.0039 | 0.4933 ± 0.0388 |
| Token-cost | **0.5311 ± 0.0007** | **0.5411 ± 0.0008** | 0.6524 ± 0.0027 | 0.5007 ± 0.0114 |
| Full | 0.5260 ± 0.0016 | 0.5327 ± 0.0018 | 0.6272 ± 0.0035 | 0.3340 ± 0.0216 |

The token-cost variant had the highest observed objective, but this result was not used to select a replacement policy.

### 8.5 Expansion-budget sensitivity

| Maximum budget | Objective | Evidence F1 | Recall | Expansions |
| --- | ---: | ---: | ---: | ---: |
| 1 | **0.5269 ± 0.0005** | 0.5329 ± 0.0010 | 0.6216 ± 0.0035 | 0.2987 ± 0.0252 |
| 2 | 0.5234 ± 0.0026 | 0.5300 ± 0.0015 | 0.6231 ± 0.0040 | 0.3300 ± 0.0552 |
| 4 | 0.5260 ± 0.0016 | **0.5327 ± 0.0018** | **0.6272 ± 0.0035** | 0.3340 ± 0.0216 |
| 6 | 0.5237 ± 0.0005 | 0.5298 ± 0.0005 | 0.6210 ± 0.0011 | 0.3060 ± 0.0072 |

Increasing the maximum budget did not consistently increase mean expansions or objective.

### 8.6 Action and coverage statistics

- PPO expanded 34.92% of explicit decisions.
- Initial evidence was sufficient for 18.80% of questions.
- PPO recovered all missing evidence for 12.15% of questions.
- Expansion success was 38.49%.
- STOP sufficiency accuracy was 20.96%.
- Hybrid anchors missed 606 supporting paragraphs.
- Across PPO seeds, 64.5% of explicit STOPs had an eligible supporting paragraph in the frontier.
- 24.2% had a supporting paragraph at the frontier top.

Eligible frontier opportunities at STOP do not prove that a longer continuation would always improve the final answer.

---

## 9. Why Dense Retrieval Has Low Precision

Dense-only precision was 0.4560 and recall was 0.5432. Precision is defined as:

\[
\text{Precision} = \frac{\text{Correct retrieved paragraphs}}{\text{All retrieved paragraphs}}
\]

Dense retrieval returns the three paragraphs most similar to the full question. It does not verify whether every retrieved paragraph is gold evidence. A distractor that shares entities or semantic terms can rank highly.

Dense-only retrieval also has no graph expansion. It cannot follow bridge entities from the initial anchors to later supporting paragraphs. This may cause:

- Low precision when distractors enter the anchor set.
- Low recall when actual supports are not textually close to the question.
- Poor performance on longer-hop questions.

Dense retrieval is still a useful baseline because it is fast and requires no graph expansion.

---

## 10. Why PPO Recall Is Lower Than Always-Expand and the Heuristic

PPO recall was 0.6272, compared with:

| Method | Recall | Mean expansions |
| --- | ---: | ---: |
| PPO | 0.6272 | 0.3340 |
| Heuristic | 0.7108 | 1.9860 |
| Always-expand | 0.7848 | 2.7400 |

PPO does not optimize recall alone. It optimizes cost-adjusted evidence quality:

\[
\text{Objective} = F1 - 0.02 \times \text{Expansions}
\]

Always-expand retrieves many more paragraphs and therefore has a high-recall upper-bound behavior. The heuristic also expands much more frequently. PPO learns to stop when the expected evidence gain is not worth the expansion cost.

Lower recall is therefore intentional under the cost-sensitive objective. The complete comparison requires recall, precision, evidence F1 and expansion cost to be considered together.

---

## 11. Official Test Evaluation

The project has 500 official test questions, but they do not contain answer or support gold labels in the local dataset.

Consequently, the test split is used only to export:

- Predicted answers.
- Retrieved paragraphs.
- Context text.
- Expansion counts.
- Retrieved and context tokens.
- Retrieval and graph timings.

Evidence precision, recall, F1 and answer quality cannot be calculated for this split.

---

## 12. Implementation and Project Structure

```text
configs/                 Dataset, graph, retrieval, RL and experiment settings
src/data/                Parsing, sampling and holdout construction
src/retrieval/           Embeddings, hybrid anchors and baselines
src/graph/               Entity extraction, graph construction and frontier
src/rl/                  Gymnasium environment, rewards, PPO and validation
src/generation/          Context, prompts and answer providers
src/evaluation/          Metrics, paired bootstrap and unified evaluation
src/experiments/         Stage 9 orchestration, reporting and verification
scripts/                 Reproducibility and metric-audit utilities
tests/                   Unit and integration tests
docs/                    Protocols and experimental findings
data/                    Raw and processed data
embeddings/              Sentence embeddings and score caches
graphs/                  Offline graph artifacts
checkpoints/             Trained PPO policies
results/                 Metrics, traces, reports and figures
```

The command-line entry point is `main.py`.

---

## 13. Reproduction Instructions

Create the environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install "torch>=2.8,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m pip check
python -m pytest -q
```

Run the main pipeline:

```powershell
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
```

Existing experiment directories are protected from accidental overwrites.

---

## 14. Verification

The implementation includes saved provenance, artifact hashes and verification checks.

The Stage 9 verification confirms:

- Holdout question alignment.
- Split and source hashes.
- Checkpoint hashes.
- Context budgets.
- Evidence-score arithmetic.
- Official test prediction exports.

A replay audit independently reproduced metric calculations for the saved holdout traces. The full pytest suite passed 43 tests in the current environment.

---

## 15. Limitations

1. The holdout is a local labeled subset of official development data, not an official test score.
2. MuSiQue test labels are unavailable locally.
3. The extractive answer provider is a debugging heuristic, not a trained answer-generation model.
4. Graph construction depends on the candidate set of each split.
5. Hybrid anchors missed 606 supporting paragraphs.
6. Hub filtering and semantic thresholds can make support paragraphs unreachable.
7. The 0.02 expansion penalty is a fixed project objective.
8. STOP accuracy and eligible STOP frontiers describe immediate opportunities, not the value of longer continuations.
9. Question-bootstrap intervals and seed standard deviations are reported separately and are unadjusted for multiple comparisons.

---

## 16. Conclusion

This project demonstrates that PPO can control graph expansion for multi-hop evidence retrieval. The learned policy achieved the highest cost-adjusted objective on the frozen holdout and used substantially fewer expansions than aggressive baselines.

The main result is not simply higher retrieval recall. PPO provides a controlled trade-off: it obtains 0.5327 evidence F1 with 0.3340 expansions per question, compared with 0.5103 evidence F1 for never-expand and 0.4985 evidence F1 for always-expand.

The token-cost reward was the highest observed reward variant, but no replacement policy was selected using the holdout. The holdout remains a frozen final evaluation set rather than a tuning set.

---

## 17. Future Scope

Possible improvements include:

- A learned reward or cost model.
- Dynamic expansion budgets.
- Better graph-relaxation strategies.
- Entity-linking beyond spaCy named entities.
- Transformer-based reranking.
- Dense passage retrieval with hard-negative training.
- Long-context answer generation.
- Learned STOP confidence calibration.
- Cross-dataset generalization.
- Larger multi-seed and multi-task experiments.
- External official test evaluation if authorized gold labels become available.

---

## 18. Main Reference Files

- [README](../README.md)
- [Stage 8 Evaluation](stage8_evaluation.md)
- [Stage 9 Protocol](stage9_protocol.md)
- [Stage 9 Experiment Report](../results/reports/stage9/report.md)
- [Stage 9 Verification](../results/reports/stage9/verification.json)
- [Stage 10 Reproducibility Verification](stage10_verification.md)
- [Development History](development-history.md)
- [Dev Comparison Summary](../results/evaluation/dev-comparison/summary.csv)
- [Reward Ablation Table](../results/reports/stage9/reward-ablation.csv)
- [Budget Sensitivity Table](../results/reports/stage9/budget-sensitivity.csv)
