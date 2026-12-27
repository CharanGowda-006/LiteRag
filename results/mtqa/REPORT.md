# LiteRag MTL-QA experimental report

## 1. Architecture

The new `mtqa` package runs alongside the original HotpotQA pipeline. The original system uses a NumPy logistic REINFORCE policy, entity linking, chunk ranking and graph expansion. Its default training can use supplied seed entities, its parameter search falls back to train when dev is absent, and its evaluator can fall back to all rows when a split is missing. The MTL-QA runner keeps official splits explicit and uses only question text and its bracketed topic at inference.

The workflow is CSV adapter → KB graph → cached embeddings → dense or graph retrieval → evaluation. The original HotpotQA files and scripts remain available unchanged.

## 2. Dataset and preprocessing

[MTL-QA v1](https://doi.org/10.5281/zenodo.7456300), Adithya M S et al., CC BY 4.0, contains `train.csv`, `dev.csv`, `test.csv` and `kb.txt`. All four downloaded files matched the published MD5 checksums. CSV columns are Question, Answer and Context. Answers are pipe-separated, with trailing newlines. Each observed question contains one bracketed topic. Context is supplied Wikipedia text and is not used for this KB retrieval experiment.

The adapter strips answer whitespace, deduplicates normalized question and answer-set pairs within each split, and rejects missing questions, empty answer sets and malformed topic spans. No malformed rows were found. Counts below come from the executed adapter.

| Split | Raw | Duplicate rows removed | Kept |
|---|---:|---:|---:|
| Train | 23,410 | 1,517 | 21,893 |
| Dev | 1,681 | 199 | 1,482 |
| Test | 1,581 | 190 | 1,391 |

The release description mentions 1–3 hop MetaQA questions, but these CSVs contain no explicit hop labels or gold paths. The implementation supports multiple graph expansions without assigning invented hop labels. The post-run audit found direct adjacency to at least one linked answer for 21,889 train, 1,482 dev and 1,391 test questions. This is a particularly weak setting for demonstrating a benefit from multi-hop expansion.

## 3. Knowledge graph

Each KB line is a directed head, relation, tail triple. The parser rejects malformed lines, removes exact duplicate triples and creates an adjacency list in both directions for traversal. The original directed relation is retained. The run built 40,124 normalized nodes and 133,582 unique triples, removing 1,159 duplicate triples from 134,741 lines. No malformed KB lines were found.

Normalization uses Unicode NFKC, case folding and word tokens. Distinct names that normalize identically share a node, which can conflate entities. The question's literal topic span is linked by normalized exact match. If unavailable, a longest matching question span is used. The observed dataset topics all linked exactly.

Initial retrieval collects incident triples from the topic. Expansion visits the most query-similar frontier node and collects incident triples. At most 64 query-ranked edges are collected per node. Literal attribute tails such as year, genre, tags, language and ratings are terminal for traversal. This avoids expanding through shared literal values. Edges and nodes are deduplicated. The final top five triples are ranked by the same cosine embedding score as dense retrieval.

## 4. RL design

The policy chooses STOP or EXPAND. It does not choose the frontier node. It observes eight features: normalized step count, log frontier size, log candidate count, best and last top-five scores, maximum and mean frontier similarity, and top-five fill fraction. Gold answers are absent from the features.

For a question, let A be the set of answer names linked to KB nodes. The score is the fraction of A present as endpoints in the top five triples. EXPAND receives the change in this score minus the step cost. STOP receives zero. Training skips questions with no linked answers. A maximum of four expansions and an empty frontier terminate an episode.

A Bernoulli logistic policy starts with zero weights and bias. Actions are sampled during training and chosen greedily at evaluation. REINFORCE uses undiscounted returns, an exponential moving return baseline, and unit-norm gradient clipping. The learning rate is 0.02. Checkpoints save weights, bias, learning rate and baseline. Epoch order and sampling are seeded.

## 5. Configuration

The embedder uses 256-dimensional hashed TF-IDF vectors fitted on KB triple text only. This is a lightweight lexical embedding, with hash collisions and no pretrained semantic model. The dense baseline scores every triple. Never Expand ranks initial topic-incident triples. Always Expand uses the same bounded graph policy until the limit or frontier exhaustion. Learned RL uses the same graph retrieval with a learned stopping decision.

Training used a random sample of 1,500 deduplicated train questions per seed, two epochs, and seeds 0, 1 and 2. Seed 0 compared costs 0.01 and 0.05 on a fixed 300-question dev sample. Both greedy policies had the same dev recall and expansion count. The lower cost 0.01 was selected by the specified tie-break. The objective was dev answer-entity recall at five minus cost times mean expansions. Other seeds used the selected cost. Test was loaded for evaluation after selection and training.

## 6. Environment

The run used Windows 11, Python 3.12.10, NumPy 2.5.5 and CPU execution with one BLAS thread. The user reports an Intel Core i5-1335U, 16 GB RAM and Intel Iris Xe graphics. The runtime reported Intel64 Family 6 Model 186 Stepping 3. GPU acceleration was unused. The cache contains float32 matrices and is memory-mapped when reused.

## 7. Duration

The complete initial run took 18.985 seconds as measured by the runner, including index construction, training and test evaluation. Training-only durations recorded in the four run directories were 0.4795 s (cost 0.01, seed 0), 0.3999 s (cost 0.05, seed 0), 0.4583 s (seed 1), and 0.4388 s (seed 2), totaling 1.7765 s. The development-only bias ablation took 0.7642 s including its evaluation. These are single local measurements and will vary.

## 8–10. Baselines, RL and metrics

The test table uses the 1,391 deduplicated questions. Every question had at least one answer name linked to a KB node. Hit is the fraction with any linked answer among top-five endpoints. Recall is the per-question fraction of distinct linked answer nodes present in those endpoints, averaged over questions. Endpoints may include the topic or attribute values. These measures do not establish that the retrieved relation answers the question.

| Method | Hit @5 | Entity recall @5 | Path reachability | Mean expansions | Mean visited | Mean triples returned | Latency ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 0.3149 | 0.1781 | N/A | 0 | 0 | 5.000 | 8.775 |
| Never | 0.9094 | 0.6454 | 1.0000 | 0 | 1.000 | 4.815 | 0.185 |
| Always | 0.8893 | 0.6196 | 1.0000 | 3.969 | 4.969 | 4.999 | 0.380 |
| RL seed 0 | 0.9094 | 0.6454 | 1.0000 | 0 | 1.000 | 4.815 | 0.111 |
| RL seed 1 | 0.9094 | 0.6454 | 1.0000 | 0 | 1.000 | 4.815 | 0.075 |
| RL seed 2 | 0.9094 | 0.6454 | 1.0000 | 0 | 1.000 | 4.815 | 0.074 |

Path reachability is the fraction of eligible questions with any linked answer among the endpoints of collected graph edges connected to the topic. It is a KB reachability proxy and has no gold path supervision. Dense has no traversal. Latency includes query encoding, linking and retrieval, excludes metric calculation, and is sensitive to method order, cache and timing noise. Dense scoring scans 133,582 triples; graph methods use a mean of 10.99 (Never/RL) or 65.14 (Always) candidate triples. Candidate counts exclude adjacency scans and are not FLOP counts.

Gold supporting evidence is absent. Evidence Precision@1/3/5, Recall@1/3/5, MRR and NDCG are unavailable. Answer accuracy is unavailable because there is no answer-generation or validated answer-selection stage. Entity recall and reachability are not answer accuracy. No gold evidence is derived from the answers or context.

## 11. Efficiency

RL matched Never Expand on all three seeds with zero greedy expansions. Always Expand used nearly four expansions and had lower answer-entity recall in this run. The latency differences between identical retrieval behavior are too small and order-dependent to establish an RL speedup. Dense retrieval scans the full embedding matrix for each query.

## 12. Ablation

The dev-only bias-policy ablation removed state-dependent weights while retaining the same training objective. On the fixed 300-question dev sample, both bias-only and full policies achieved hit 0.8900, recall 0.6382 and zero greedy expansions. The ablation provides no evidence that state features improved the decision in this configuration. Its checkpoint and metrics are in `ablation/`.

## 13. Limitations and split integrity

The audit found no normalized question overlap between train and dev or dev and test. One test question overlaps the full train split, but none overlap the actual 1,500-question training samples for seeds 0, 1 or 2. Topic overlap exists across splits, and the full public KB is shared. The experiment measures unseen sampled questions in a transductive KB, with no guarantee of unseen entities or paraphrase families. See `audit.json` for counts.

The question supplies a topic span, which makes graph retrieval easier than unannotated entity linking. Context is unused, KB relations are not conditioned on question intent by a learned semantic model, and name normalization can merge distinct entities. Most answers are directly adjacent. Top-five endpoint coverage can reward irrelevant triples. The limited training sample and two epochs do not establish convergence or broad generalization.

## 14. Reproducibility

Follow the commands in the root README. `preprocessing.json` records the graph fingerprint and counts. `tuning.json` records development selection. `environment.json` records runtime and configuration. Each training directory contains a policy checkpoint, configuration, epoch progress, duration and training log. `results.csv`, `results.json` and `comparison.svg` contain measured results. Data and embedding caches are generated locally. The offline unit tests also passed in a newly created virtual environment with the pinned dependency.

## 15. Conclusion

In this experiment RL matched Never Expand and did not demonstrate adaptive expansion or a quality improvement over it. It avoided the expansion cost of Always Expand, which also reduced recall relative to the initial retrieval. The near-universal direct adjacency and the bias-only ablation limit claims about learned multi-hop reasoning. A future study needs questions with demonstrably necessary multi-hop paths and independently labeled evidence to test that claim.
