# Stage 4 findings

## Scope

The analysis used the 300 labeled development questions, three initial anchors and a maximum of four expansions. No test labels or RL policy were used. The default graph settings remained unchanged.

## Coverage and connectivity

Hybrid anchors contained all support on 53 of 300 questions. Mean initial recall was 0.5364, compared with 0.5461 for dense anchors. The mean recall ceiling at three paragraphs was 0.9583.

Hybrid anchors missed 390 supporting paragraphs. The candidate-restricted graph connected 351 of them to an anchor before filtering. The hub filter left 338 reachable. The default semantic threshold left three reachable. The depth limit removed none of those three.

Always-expand recovered all three reachable missing paragraphs, adding 20 irrelevant paragraphs across the sample. Its mean F1 was 0.4811 versus 0.4805 for never-expand. The planning oracle found no additional recoverable support under these strict settings.

## Threshold sensitivity

| Setting | Mean F1 | Mean recall | Mean expansions |
| --- | ---: | ---: | ---: |
| No expansion | 0.4805 | 0.5364 | 0.00 |
| Default threshold 0.30–0.75, hub 100 | 0.4811 | 0.5406 | 0.08 |
| Threshold 0.00–0.00, hub 100 | 0.4887 | 0.8186 | 3.18 |
| Threshold 0.05–0.20, hub 50 | 0.4885 | 0.7867 | 2.87 |

The relaxed hub-50 setting reduced mean precision to 0.3698 from 0.4489 at initial retrieval. It recovered 207 missing supporting paragraphs and added 654 irrelevant paragraphs. It provides more room to study stopping decisions while retaining hub filtering. I recommend evaluating it as the initial Stage 5 environment setting, subject to approval.

At that relaxed setting, the planning oracle recovered up to 295 missing supporting paragraphs within budget, compared with 207 for greedy expansion. The runtime frontier also skipped an available supporting paragraph on 327 of 534 steps where one was available. Frontier ranking is therefore worth investigating. The planning oracle can use shortest paths through selected paragraphs, so its result is an upper bound on runtime performance.

With a cost of 0.02 F1 units per expansion, no expansion had the best cost-adjusted objective among the evaluated variants. Reward coefficients will need separate validation in Stage 6. No claim about PPO performance is possible yet.

## Reproduce

~~~powershell
python main.py --graph-config configs/graph_stage4.yaml diagnose --split dev
python main.py --graph-config configs/graph_stage4.yaml diagnose-sweep
python main.py diagnose --split dev --anchor hybrid --threshold-low 0.05 --threshold-high 0.20 --hub-degree 50 --output results/diagnostics/stage4/relaxed-dev
python -m pytest -q
~~~

The diagnostics write per-question CSV and JSONL, grouped summaries, manifests and plots under results/diagnostics/stage4. The sweep is configured in configs/diagnostics.yaml. All reachability fractions use initially missing supporting paragraphs as their denominator. Conditional full recovery uses questions with missing support as its denominator.
