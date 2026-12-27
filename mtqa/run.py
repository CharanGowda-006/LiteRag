"""Run CPU MTL-QA experiments. Invoke with python -m mtqa.run --help."""
import os
# Small matrix-vector operations are faster and more repeatable with one BLAS thread.
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
import json
import platform
import random
import time
from pathlib import Path
import numpy as np
from .data import Graph, load_split
from .model import Index, Env, Policy, rollout, STOP, EXPAND

def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")

def samples(rows, limit, seed):
    if not limit or limit >= len(rows):
        return list(rows)
    return random.Random(seed).sample(rows, limit)

def query(index, graph, row):
    return index.query(row["question"]), graph.link(row["question"], row["topic"])

def train(index, graph, rows, out, seed, cost, epochs, limit, resume=False):
    out.mkdir(parents=True, exist_ok=True)
    config = {"seed": seed, "cost": cost, "epochs": epochs, "limit": limit,
              "max_steps": 4, "k": 5, "fanout": 64, "lr": .02}
    checkpoint, cfg = out / "policy.npz", out / "config.json"
    policy, start = Policy(), 0
    if resume and checkpoint.exists():
        old = json.loads(cfg.read_text(encoding="utf-8"))
        if old != config:
            raise ValueError("Resume configuration differs")
        state = json.loads((out / "progress.json").read_text(encoding="utf-8"))
        policy, start = Policy.load(checkpoint), state["epoch"]
    dump(cfg, config)
    selected = samples(rows, limit, seed)
    env = Env(index, cost=cost)
    start_time = time.perf_counter()
    for epoch in range(start, epochs):
        rng = np.random.default_rng(seed * 100003 + epoch)
        order = rng.permutation(len(selected))
        returns, steps, eligible = [], [], 0
        for i in order:
            row = selected[i]
            gold = graph.answer_ids(row["answers"])
            if not gold:
                continue
            eligible += 1
            q, seeds = query(index, graph, row)
            trajectory = rollout(env, q, seeds, lambda f: policy.act(f, rng), gold)
            # Sampling probabilities must be those used to draw each action.
            # The policy stays fixed throughout the rollout.
            trajectory = [(f,a,r,policy.prob(f)) for f,a,r,_ in trajectory]
            returns.append(policy.update(trajectory))
            steps.append(env.steps)
        log = {"epoch": epoch+1, "eligible": eligible,
               "mean_return": float(np.mean(returns)) if returns else None,
               "mean_steps": float(np.mean(steps)) if steps else None,
               "seconds": time.perf_counter()-start_time}
        print("train", seed, cost, log, flush=True)
        policy.save(checkpoint)
        dump(out / "progress.json", {"epoch": epoch+1})
        with (out / "training.jsonl").open("a" if epoch else "w", encoding="utf-8") as f:
            f.write(json.dumps(log)+"\n")
    dump(out / "duration.json", {"seconds_this_invocation": time.perf_counter()-start_time})
    return policy

def entity_metrics(graph, ids, gold):
    if not gold:
        return None, None
    found = {n for i in ids for n in (graph.edges[i][0], graph.edges[i][2])}
    return float(bool(found & gold)), len(found & gold)/len(gold)

def evaluate(index, graph, rows, policy, cost, methods=("dense","never","always","rl")):
    env = Env(index, cost=cost)
    records = {m: [] for m in methods}
    for row in rows:
        gold = graph.answer_ids(row["answers"])
        for method in methods:
            t = time.perf_counter()
            q, seeds = query(index, graph, row)
            path = None
            if method == "dense":
                ids = index.dense(q, 5)
                steps, visited, candidates = 0, 0, len(graph.edges)
            else:
                choose = {"never": lambda f: STOP, "always": lambda f: EXPAND,
                          "rl": lambda f: policy.act(f)}[method]
                rollout(env, q, seeds, choose)
                ids = env.top()
                steps, visited, candidates = env.steps, len(env.visited), len(env.candidates)
                if gold:
                    # All collected edges are connected to a seed through KB edges.
                    found = {n for i in env.candidates for n in (graph.edges[i][0], graph.edges[i][2])}
                    path = float(bool(found & gold))
            elapsed = time.perf_counter()-t
            hit, recall = entity_metrics(graph, ids, gold)
            records[method].append({"hit": hit, "recall": recall, "path": path,
                "steps": steps, "visited": visited, "candidates": candidates,
                "latency_ms": elapsed*1000, "chunks": len(ids)})
    result = {}
    for method, rec in records.items():
        def avg(key):
            vals = [r[key] for r in rec if r[key] is not None]
            return float(np.mean(vals)) if vals else None
        result[method] = {"questions": len(rec), "eligible": sum(r["hit"] is not None for r in rec),
            "answer_entity_hit_at_5": avg("hit"), "answer_entity_recall_at_5": avg("recall"),
            "graph_path_success": avg("path"), "mean_expansions": avg("steps"),
            "mean_visited_entities": avg("visited"), "mean_candidate_triples": avg("candidates"),
            "mean_retrieved_triples": avg("chunks"), "mean_latency_ms": avg("latency_ms")}
    return result

def report(out, results):
    dump(out / "results.json", results)
    flat = [{"run": run, "method": method, **metrics}
            for run, values in results.items() for method, metrics in values.items()]
    if flat:
        with (out / "results.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
    # SVG uses only actual measured values, with an explicit unit for each panel.
    first = next(iter(results.values()))
    colors = ["#4477aa","#66a88a","#cc8844","#8855aa"]
    panels = [("answer_entity_hit_at_5","Answer entity hit @5",1.),
              ("mean_expansions","Mean expansions", max(1.,max(v["mean_expansions"] for v in first.values())))]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="340" viewBox="0 0 760 340">',
           '<rect width="760" height="340" fill="white"/>']
    for panel,(key,title,scale) in enumerate(panels):
        x = 20+panel*375
        svg.append(f'<text x="{x}" y="28" font-size="17" font-family="sans-serif">{title}</text>')
        for j,(name,v) in enumerate(first.items()):
            y=55+j*65
            val=v[key]
            width=0 if val is None else 235*val/scale
            svg.append(f'<text x="{x}" y="{y+13}" font-size="13" font-family="sans-serif">{name}</text>')
            svg.append(f'<rect x="{x+70}" y="{y}" width="{width:.2f}" height="20" fill="{colors[j%4]}"/>')
            label="N/A" if val is None else f"{val:.3f}"
            svg.append(f'<text x="{x+70+width+3:.2f}" y="{y+14}" font-size="11" font-family="sans-serif">{label}</text>')
    svg.append('</svg>')
    (out / "comparison.svg").write_text("".join(svg), encoding="utf-8")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/mtlqa"))
    ap.add_argument("--cache", type=Path, default=Path(".cache/mtqa"))
    ap.add_argument("--out", type=Path, default=Path("results/mtqa"))
    ap.add_argument("--train-limit", type=int, default=1500)
    ap.add_argument("--dev-limit", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--resume", action="store_true")
    args=ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t=time.perf_counter()
    train_rows, tc=load_split(args.data/"train.csv")
    dev_rows, dc=load_split(args.data/"dev.csv")
    graph=Graph(args.data/"kb.txt")
    index=Index(graph,args.cache)
    dump(args.out/"preprocessing.json", {"train":tc,"dev":dc,"entities":len(graph.names),
        "triples":len(graph.edges),"rejected_kb":graph.rejected,"duplicate_kb":graph.duplicates,
        "fingerprint":graph.fingerprint()})
    dev=samples(dev_rows,args.dev_limit,12345)
    configs=[]
    for cost in (.01,.05):
        policy=train(index,graph,train_rows,args.out/f"tune_{cost}",0,cost,args.epochs,args.train_limit,args.resume)
        res=evaluate(index,graph,dev,policy,cost,("rl",))["rl"]
        configs.append({"cost":cost,**res})
    # Fixed development objective: recall minus the candidate's expansion cost.
    best=max(configs,key=lambda x: ((x["answer_entity_recall_at_5"] or 0)-x["cost"]*x["mean_expansions"],-x["cost"]))
    cost=best["cost"]
    dump(args.out/"tuning.json", {"objective":"dev answer entity recall@5 - cost * mean expansions",
                                  "candidates":configs,"selected_cost":cost})
    seeds=[int(s) for s in args.seeds.split(",")]
    policies={}
    for seed in seeds:
        if seed==0:
            policies[seed]=Policy.load(args.out/f"tune_{cost}"/"policy.npz")
        else:
            policies[seed]=train(index,graph,train_rows,args.out/f"seed_{seed}",seed,cost,args.epochs,args.train_limit,args.resume)
    # Test is loaded only after all selection and training are complete.
    test, xc=load_split(args.data/"test.csv")
    results={}
    for i,(seed,policy) in enumerate(policies.items()):
        results[f"seed_{seed}"]=evaluate(index,graph,test,policy,cost,
            ("dense","never","always","rl") if i==0 else ("rl",))
    report(args.out,results)
    dump(args.out/"environment.json", {"python":platform.python_version(),"numpy":np.__version__,
        "platform":platform.platform(),"processor":platform.processor(),"test":xc,
        "elapsed_seconds":time.perf_counter()-t,"train_limit":args.train_limit,
        "dev_limit":args.dev_limit,"epochs":args.epochs,"seeds":seeds,"selected_cost":cost})
    print(json.dumps(results,indent=2),flush=True)

if __name__ == "__main__":
    main()
