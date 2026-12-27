"""Post-run split and KB coverage audit. Does not select model parameters."""
import argparse
import json
from collections import Counter
from pathlib import Path
from .data import Graph, load_split, normalize
from .run import samples

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("data/mtlqa"))
    p.add_argument("--out",type=Path,default=Path("results/mtqa/audit.json"))
    p.add_argument("--train-limit",type=int,default=1500)
    args=p.parse_args()
    splits={s:load_split(args.data/(s+".csv"))[0] for s in ("train","dev","test")}
    g=Graph(args.data/"kb.txt")
    out={"overlap":{},"coverage":{}}
    for a,b in (("train","dev"),("train","test"),("dev","test")):
        for label,fn in (("question",lambda r:normalize(r["question"])),
                         ("topic",lambda r:normalize(r["topic"]))):
            keys={fn(r) for r in splits[a]}
            out["overlap"][a+"_"+b+"_"+label]=sum(fn(r) in keys for r in splits[b])
    for seed in (0,1,2):
        keys={normalize(r["question"]) for r in samples(splits["train"],args.train_limit,seed)}
        out["overlap"][f"sampled_train_seed_{seed}_test_question"]=sum(normalize(r["question"]) in keys for r in splits["test"])
    # Hop labels are absent. Count direct KB adjacency as a diagnostic only.
    for split in ("train","dev","test"):
        c=Counter()
        for row in splits[split]:
            seed=g.link(row["question"],row["topic"])
            gold=g.answer_ids(row["answers"])
            c["questions"]+=1
            c["exact_topic_linked"]+=normalize(row["topic"]) in g.index
            c["answer_linked"]+=bool(gold)
            c["answer_strings"]+=len(row["answers"])
            c["linked_answer_entities"]+=len(gold)
            if seed:
                direct={n for e in g.adj[seed[0]] for n in (g.edges[e][0],g.edges[e][2])}
                c["any_answer_direct"]+=bool(gold & direct)
                c["all_linked_answers_direct"]+=bool(gold) and gold <= direct
        out["coverage"][split]=dict(c)
    args.out.write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(json.dumps(out,indent=2))
if __name__=="__main__":
    main()
