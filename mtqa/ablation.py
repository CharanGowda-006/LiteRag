"""Development-only bias-policy ablation using the frozen selected cost."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
import json
import time
from pathlib import Path
import numpy as np
from .data import Graph, load_split
from .model import Index, Env, Policy, rollout
from .run import samples, query, evaluate, dump

class BiasPolicy(Policy):
    def update(self, trajectory):
        result=super().update(trajectory)
        self.w[:]=0
        return result

def main():
    out=Path("results/mtqa/ablation")
    out.mkdir(parents=True,exist_ok=True)
    base=Path("results/mtqa")
    cost=json.loads((base/"tuning.json").read_text(encoding="utf-8"))["selected_cost"]
    g=Graph("data/mtlqa/kb.txt")
    idx=Index(g,".cache/mtqa")
    train,_=load_split("data/mtlqa/train.csv")
    dev,_=load_split("data/mtlqa/dev.csv")
    selected=samples(train,1500,0)
    env=Env(idx,cost=cost)
    p=BiasPolicy()
    start=time.perf_counter()
    logs=[]
    for ep in range(2):
        rng=np.random.default_rng(ep)
        rets=[]
        for i in rng.permutation(len(selected)):
            row=selected[i]
            gold=g.answer_ids(row["answers"])
            if not gold:
                continue
            q,seeds=query(idx,g,row)
            tr=rollout(env,q,seeds,lambda f:p.act(f,rng),gold)
            rets.append(p.update([(f,a,r,p.prob(f)) for f,a,r,_ in tr]))
        logs.append({"epoch":ep+1,"mean_return":float(np.mean(rets))})
    p.save(out/"bias_policy.npz")
    dev=samples(dev,300,12345)
    full=Policy.load(base/f"tune_{cost}"/"policy.npz")
    results={"bias_only":evaluate(idx,g,dev,p,cost,("rl",))["rl"],
             "full":evaluate(idx,g,dev,full,cost,("rl",))["rl"],
             "training_log":logs,"seconds":time.perf_counter()-start,
             "split":"dev","seed":0,"cost":cost}
    dump(out/"results.json",results)
    print(json.dumps(results,indent=2))
if __name__=="__main__":
    main()
