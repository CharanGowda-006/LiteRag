"""Summarize the frozen Stage 9 experiments and produce research figures."""
import csv
import json
import os
from pathlib import Path
import tempfile

from src.evaluation.statistics import mean_std, paired_bootstrap
from src.experiments.stage9 import write_json

METRICS = ("objective", "f1", "precision", "recall", "precision_at_k", "recall_at_k", "mrr_at_k",
           "ndcg_at_k", "answer_in_retrieved_context", "answer_em", "answer_f1",
           "expansions", "retrieved_paragraphs", "retrieved_tokens", "retrieval_seconds",
           "graph_seconds", "generation_seconds", "estimated_api_cost", "expand_frequency",
           "stop_frequency", "episode_length", "cumulative_reward", "expansion_success_rate",
           "stop_accuracy", "initial_sufficient", "recovered_any", "recovered_all",
           "recovery_given_initial_miss")
PAIRED = ("objective", "f1", "precision", "recall", "expansions", "retrieved_tokens", "recovered_all")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def csv_rows(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def method_summary(directory):
    summary = read_json(Path(directory) / "summary.json")
    result = []
    for hop in ["all"] + sorted({r["hop_count"] for r in summary if r["hop_count"] != "all"}):
        rows = [r for r in summary if r["hop_count"] == hop]
        for row in rows:
            if not row["method"].startswith("ppo_seed_"):
                result.append({"method": row["method"], "hop_count": hop, "questions": row["questions"],
                               **{k: row.get(k) for k in METRICS}})
        ppo = [r for r in rows if r["method"].startswith("ppo_seed_")]
        if ppo:
            record = {"method": "ppo", "hop_count": hop, "questions": ppo[0]["questions"]}
            for key in METRICS:
                stats = mean_std([r.get(key) for r in ppo])
                record[key], record[key + "_sd"] = stats["mean"], stats["std"]
            result.append(record)
    return result


def ppo_scores(directory):
    values = {}
    with (Path(directory) / "traces.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            trace = json.loads(line)
            if trace["method"].startswith("ppo_seed_"):
                values.setdefault(trace["question_id"], []).append(trace["metrics"])
    return {metric: {qid: mean_std([v.get(metric) for v in rows])["mean"]
                     for qid, rows in values.items()} for metric in PAIRED}


def diagnostics(directory):
    groups = {}
    with (Path(directory) / "traces.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            t = json.loads(line)
            group = groups.setdefault(t["method"], {"questions": 0, "immediate_stop": 0,
                "initial_missing": 0, "any_recovery": 0, "full_recovery": 0, "expansions": 0,
                "useful_expansions": 0, "explicit_stops": 0, "sufficient_stops": 0,
                "termination_reasons": {}})
            group["questions"] += 1
            gold = set(t["supporting_ids"] or [])
            current = set(t["initial_ids"])
            actions = [a for a in t["actions"] if not a.get("forced")]
            group["immediate_stop"] += int(bool(actions) and actions[0]["action"] == 0)
            group["initial_missing"] += int(bool(gold - current))
            group["any_recovery"] += int(t["metrics"].get("recovered_any", 0))
            group["full_recovery"] += int(t["metrics"].get("recovered_all", 0))
            for a in actions:
                pid = a.get("expanded_id")
                if a["action"] == 1:
                    group["expansions"] += 1
                    group["useful_expansions"] += int(pid in gold and pid not in current)
                else:
                    group["explicit_stops"] += 1
                    group["sufficient_stops"] += int(gold <= current)
                if pid:
                    current.add(pid)
            reason = t.get("termination_reason") or "unknown"
            counts = group["termination_reasons"]
            counts[reason] = counts.get(reason, 0) + 1
    return groups


def plots(output, base, rewards, budgets, training_dir):
    with tempfile.TemporaryDirectory(prefix="stage9-mpl-") as cache:
        old = os.environ.get("MPLCONFIGDIR")
        if old is None:
            os.environ["MPLCONFIGDIR"] = cache
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            figures = output / "figures"
            figures.mkdir()
            overall = [r for r in base if r["hop_count"] == "all"]
            labels = [r["method"] for r in overall]
            x = list(range(len(labels)))
            fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
            for offset, metric in zip((-.24, 0, .24), ("precision", "recall", "f1")):
                axes[0].bar([i + offset for i in x], [r[metric] for r in overall], .24, label=metric)
            axes[0].set_xticks(x, labels, rotation=25, ha="right")
            axes[0].set_ylabel("Evidence score")
            axes[0].legend()
            axes[1].bar(x, [r["expansions"] for r in overall])
            axes[1].set_xticks(x, labels, rotation=25, ha="right")
            axes[1].set_ylabel("Expansions per question")
            fig.savefig(figures / "evidence-and-efficiency.png", dpi=150)
            plt.close(fig)
            fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
            for method in labels:
                rows = [r for r in base if r["method"] == method and r["hop_count"] != "all"]
                ax.plot([r["hop_count"] for r in rows], [r["f1"] for r in rows], marker="o", label=method)
            ax.set(xlabel="Question hops", ylabel="Evidence F1", xticks=[2, 3, 4])
            ax.legend()
            fig.savefig(figures / "f1-by-hop.png", dpi=150)
            plt.close(fig)
            for data, title, file in ((rewards, "Reward variant", "reward-ablation.png"),
                                      (budgets, "Maximum expansions", "budget-sensitivity.png")):
                fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
                labels2 = [str(r["setting"]) for r in data]
                for ax, metric in zip(axes, ("f1", "expansions")):
                    ax.bar(labels2, [r[metric] for r in data],
                           yerr=[r.get(metric + "_sd") or 0 for r in data], capsize=3)
                    ax.set(xlabel=title, ylabel=metric)
                fig.savefig(figures / file, dpi=150)
                plt.close(fig)
            ppo = next(r for r in overall if r["method"] == "ppo")
            fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
            axes[0].bar(["EXPAND", "STOP"], [ppo["expand_frequency"], ppo["stop_frequency"]])
            axes[0].set_ylabel("Fraction of explicit decisions")
            axes[1].bar(["Initial sufficient", "Any recovered", "All recovered"],
                        [ppo["initial_sufficient"], ppo["recovered_any"], ppo["recovered_all"]])
            axes[1].set_ylabel("Fraction of questions")
            axes[1].tick_params(axis="x", labelrotation=15)
            fig.savefig(figures / "ppo-actions-and-recovery.png", dpi=150)
            plt.close(fig)
            fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
            for directory in sorted(Path(training_dir).glob("seed-*")):
                with (directory / "episodes.jsonl").open(encoding="utf-8") as stream:
                    episodes = [json.loads(line) for line in stream]
                returns, xs, ys = [], [], []
                for ep in episodes:
                    returns.append(ep["return"])
                    xs.append(ep["step"])
                    ys.append(sum(returns[-50:]) / min(50, len(returns)))
                ax.plot(xs, ys, label=directory.name)
            ax.set(xlabel="Training steps", ylabel="50-episode mean return")
            ax.legend()
            fig.savefig(figures / "training-reward.png", dpi=150)
            plt.close(fig)
        finally:
            if old is None:
                os.environ.pop("MPLCONFIGDIR", None)


def formatted(value, sd=None):
    if value is None:
        return "—"
    return f"{value:.4f}" + (f" ± {sd:.4f}" if sd is not None else "")


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |"] +
                     ["| " + " | ".join(str(v) for v in row) + " |" for row in rows])


def generate_report(root, plan_dir, evaluation_dir, output, samples=None):
    root, plan_dir, evaluation_dir, output = map(Path, (root, plan_dir, evaluation_dir, output))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Report directory is not empty: {output}")
    frozen = read_json(plan_dir / "evaluation-plan.json")
    plan = frozen["training_plan"]
    settings, jobs = plan["settings"], plan["jobs"]
    names = ["base-full"] + [j["name"] for j in jobs]
    directories = {name: evaluation_dir / "holdout" / name for name in names}
    for directory in list(directories.values()) + [evaluation_dir / "test" / "base-full"]:
        manifest = read_json(directory / "manifest.json")
        if manifest["status"] != "completed" or manifest["limit"] is not None:
            raise ValueError(f"Incomplete evaluation: {directory}")
        if manifest["split"] == "holdout" and (
                manifest["provenance"]["inputs_sha256"] != plan["holdout_inputs_sha256"] or
                manifest["provenance"]["labels_sha256"] != plan["holdout_labels_sha256"]):
            raise ValueError("Holdout evaluation differs from the frozen split")
    summaries = {name: method_summary(directory) for name, directory in directories.items()}
    base = summaries["base-full"]
    base_ppo = next(r for r in base if r["method"] == "ppo" and r["hop_count"] == "all")
    rewards, budgets = [], []
    for variant in settings["reward_variants"]:
        name = "base-full" if variant == "full" else f"reward-{variant}"
        row = next(r for r in summaries[name] if r["method"] == "ppo" and r["hop_count"] == "all")
        rewards.append({**row, "setting": variant})
    for budget in settings["expansion_budgets"]:
        name = "base-full" if budget == settings["base_budget"] else f"budget-{budget}"
        row = next(r for r in summaries[name] if r["method"] == "ppo" and r["hop_count"] == "all")
        budgets.append({**row, "setting": budget})
    output.mkdir(parents=True, exist_ok=True)
    coverage_report = None
    if samples is not None:
        from src.experiments.stage9_diagnostics import analyze_holdout
        coverage_report = analyze_holdout(root, samples, settings["base_experiment"], evaluation_dir, output)
    csv_rows(output / "comparison-by-hop.csv", base)
    csv_rows(output / "reward-ablation.csv", rewards)
    csv_rows(output / "budget-sensitivity.csv", budgets)
    diag = {name: diagnostics(path) for name, path in directories.items()}
    write_json(output / "diagnostics.json", diag)
    diag_rows = [{"experiment": name, "method": method, **{k: v for k, v in values.items()
                  if k != "termination_reasons"}} for name, group in diag.items() for method, values in group.items()]
    csv_rows(output / "diagnostics.csv", diag_rows)
    base_scores = ppo_scores(directories["base-full"])
    paired = []
    for name in names[1:]:
        scores = ppo_scores(directories[name])
        for metric in PAIRED:
            result = paired_bootstrap(scores[metric], base_scores[metric], settings["bootstrap_samples"],
                                      settings["bootstrap_seed"], settings["confidence_level"])
            paired.append({"comparison": f"{name} minus base-full", "metric": metric, **result})
    csv_rows(output / "paired-experiments.csv", paired)
    write_json(output / "paired-experiments.json", paired)
    baseline_pairs = read_json(directories["base-full"] / "paired-bootstrap.json")
    csv_rows(output / "paired-ppo-vs-baselines.csv", baseline_pairs)
    test_summary = read_json(evaluation_dir / "test" / "base-full" / "summary.json")
    csv_rows(output / "official-test-efficiency.csv", test_summary)
    plots(output, base, rewards, budgets, root / settings["base_experiment"])
    overall = [r for r in base if r["hop_count"] == "all"]
    comparison = table(["Method", "Objective", "Evidence F1", "Precision", "Recall", "Expansions", "Answer F1"],
        [[r["method"], formatted(r["objective"], r.get("objective_sd")), formatted(r["f1"], r.get("f1_sd")),
          formatted(r["precision"], r.get("precision_sd")), formatted(r["recall"], r.get("recall_sd")),
          formatted(r["expansions"], r.get("expansions_sd")), formatted(r["answer_f1"], r.get("answer_f1_sd"))]
         for r in overall])
    def sensitivity(rows):
        return table(["Setting", "Objective", "Evidence F1", "Recall", "Expansions"],
            [[r["setting"], formatted(r["objective"], r["objective_sd"]), formatted(r["f1"], r["f1_sd"]), formatted(r["recall"], r["recall_sd"]),
              formatted(r["expansions"], r["expansions_sd"])] for r in rows])
    primary_pairs = [r for r in baseline_pairs if r["metric"] in ("objective", "f1")]
    ci_table = table(["Comparison", "Metric", "Difference", "Paired interval"],
        [[r["comparison"], r["metric"], formatted(r["difference"]),
          f"[{formatted(r['ci_low'])}, {formatted(r['ci_high'])}]"] for r in primary_pairs])
    hop_table = table(["Hop", "PPO F1", "PPO recall", "PPO expansions"],
        [[r["hop_count"], formatted(r["f1"], r["f1_sd"]), formatted(r["recall"], r["recall_sd"]),
          formatted(r["expansions"], r["expansions_sd"])] for r in base
         if r["method"] == "ppo" and r["hop_count"] != "all"])
    random_row = next(r for r in overall if r["method"] == "random")
    best_fixed = max((r for r in overall if r["method"] != "ppo"), key=lambda r: r["objective"])
    objective_pair = next(r for r in primary_pairs if r["metric"] == "objective" and
                          r["comparison"] == f"ppo_mean minus {best_fixed['method']}")
    interpretation = (f"PPO's mean cost-adjusted objective was {formatted(base_ppo['objective'])}, "
                      f"versus {formatted(best_fixed['objective'])} for the highest-scoring fixed "
                      f"or random baseline ({best_fixed['method']}). The paired difference was "
                      f"{formatted(objective_pair['difference'])} with interval "
                      f"[{formatted(objective_pair['ci_low'])}, {formatted(objective_pair['ci_high'])}]. "
                      f"PPO used {formatted(base_ppo['expansions'])} expansions per question, "
                      f"compared with {formatted(best_fixed['expansions'])} for that baseline.")
    token_pair = next(r for r in paired if r["comparison"] == "reward-token_cost minus base-full"
                      and r["metric"] == "objective")
    reward_interpretation = (f"The token-cost variant differed from full reward by "
                             f"{formatted(token_pair['difference'])} on the objective "
                             f"[{formatted(token_pair['ci_low'])}, {formatted(token_pair['ci_high'])}]. "
                             "This comparison is exploratory without multiplicity adjustment. "
                             "No replacement policy was selected using the holdout.")
    budget_trend = ("Larger maximum budgets did not consistently increase mean expansions."
                    if any(budgets[i]["expansions"] > budgets[i + 1]["expansions"]
                           for i in range(len(budgets) - 1)) else
                    "Mean expansions increased or stayed constant as the maximum budget grew.")
    budget_interpretation = ("Across independently trained budgets, the mean objective ranged from "
                             f"{formatted(min(r['objective'] for r in budgets))} to "
                             f"{formatted(max(r['objective'] for r in budgets))}. "
                             + budget_trend)
    always = next(r for r in overall if r["method"] == "always_expand")
    recall_tradeoff = (f"Always-expand achieved recall {formatted(always['recall'])} at "
                       f"{formatted(always['expansions'])} expansions per question. "
                       f"PPO achieved recall {formatted(base_ppo['recall'])} at "
                       f"{formatted(base_ppo['expansions'])} expansions. "
                       "The cost-adjusted comparison depends on the chosen expansion penalty.")
    stop_interpretation = ""
    if coverage_report:
        stops = coverage_report["stop_opportunities"].values()
        total = sum(r["stops"] for r in stops)
        if total:
            stop_interpretation = (f"Across PPO seeds, {sum(r['gold_frontier'] for r in stops) / total:.1%} "
                f"of explicit STOPs had an eligible supporting paragraph in the frontier, and "
                f"{sum(r['gold_top1'] for r in stops) / total:.1%} had one at the top. "
                "These counts describe immediate opportunities and do not establish the value of longer continuations.")
    coverage_text = ""
    if coverage_report:
        c = coverage_report["coverage_totals"]
        coverage_text = (f"Hybrid anchors missed {c['missing']} supporting paragraphs. "
                         f"Of these, {c['disconnected']} were disconnected, {c['hub_blocked']} were blocked by "
                         f"the hub filter, {c['semantic_blocked']} by the semantic threshold and "
                         f"{c['depth_blocked']} by the depth limit. Frontier opportunities at explicit PPO "
                         "stops are recorded in coverage-and-stop-opportunities.json.")
    report = [
        "# Stage 9 experiment report",
        f"Evaluation uses {settings['holdout_size']} unused official development questions. "
        "The holdout was frozen before evaluation and excluded from training and checkpoint selection. "
        "Official test predictions are exported separately without gold-dependent scores.",
        "## Baselines and PPO",
        "PPO values show mean ± sample standard deviation across the three training seeds. "
        "Answer scores use the extractive debugging provider.",
        comparison,
        "## Paired comparisons",
        "Intervals resample questions after averaging PPO scores across seeds per question. "
        "They are unadjusted for multiple comparisons.",
        ci_table,
        "## Hop depth",
        hop_table,
        "## Reward ablation",
        sensitivity(rewards),
        "## Expansion budget",
        "Each budget was trained independently with the same seed set and training budget. "
        "The full-reward, budget-four run reuses Stage 7 checkpoints.",
        sensitivity(budgets),
        "## Actions and evidence recovery",
        f"PPO expanded {formatted(base_ppo['expand_frequency'])} of explicit decisions. "
        f"Initial evidence was sufficient for {formatted(base_ppo['initial_sufficient'])} of questions. "
        f"Among initially incomplete questions, PPO recovered all missing evidence at rate "
        f"{formatted(base_ppo['recovery_given_initial_miss'])}. "
        f"Random-policy evidence F1 was {formatted(random_row['f1'])}.",
        f"PPO expansion success was {formatted(base_ppo['expansion_success_rate'])}; "
        f"STOP sufficiency accuracy was {formatted(base_ppo['stop_accuracy'])}. "
        "Forced endings are excluded from STOP accuracy.",
        "## Interpretation",
        coverage_text,
        interpretation,
        recall_tradeoff,
        reward_interpretation,
        budget_interpretation,
        stop_interpretation,
        "Compare evidence F1 and recall alongside expansions and retrieved tokens. "
        "The frozen selection objective was dev F1 minus 0.02 times expansions. "
        "The holdout was not used to select a policy or tune a setting. "
        "Question-bootstrap intervals and seed variation describe different sources of uncertainty.",
        "## Files",
        "CSV tables contain full metrics, hop breakdowns, paired experiment differences and diagnostics. "
        "Figures show evidence quality, retrieval cost, hop depth, reward ablations, budget sensitivity, "
        "actions, recovery and training returns. Official test efficiency is reported without labels.",
    ]
    (output / "report.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")
    return {"report": str(output / "report.md"), "figures": str(output / "figures")}
