# Examiner demonstration guide

1. Start the server using the PowerShell commands in README.md. Open Overview and explain the recorded 500-question holdout results.
2. Open System Status. Confirm the chosen split has inputs, embeddings, graph and Windows score cache. Select dev in Interactive demo.
3. Run Never-expand. Inspect the initial anchors, evidence citations and measured latency.
4. Run Always-expand and Heuristic-adaptive on the same question. Expand the frontier details to compare decisions and budgets.
5. If a matching trained checkpoint is present, select PPO and run it. Inspect actual STOP or EXPAND decisions. If unavailable, explain the setup message.
6. Open the graph from the result. Pan, zoom and select nodes to inspect actual relationships.
7. Open Workflow to inspect the stages. Open Strategy comparison to distinguish recorded holdout metrics from current single-question runs.
8. Finish with Methodology. Explain the cost-adjusted objective and the distinction between evidence retrieval and answer accuracy.

The official test split has no gold support labels. Use a labeled development question for live evidence metrics.
