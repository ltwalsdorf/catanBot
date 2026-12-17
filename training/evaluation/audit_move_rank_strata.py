"""Report held reliability and split-tape outcome agreement without refitting."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

from train_planning_v2 import save


def report(rows,weights,margin):
    counts=Counter()
    support=Counter()
    obs=defaultdict(list)
    for r in rows:
        name="/".join((r["fold"],r["stratum"],"strict" if r["strict"] else "ordinary"))
        counts[name]+=1
        if not (p:=r["position"]):
            continue
        support[name]+=1
        if r["fold"]!="hold":
            continue
        moves=p["actions"]
        scores=[sum(a*b for a,b in zip(w["features"],weights)) for w in moves]
        selected=max(range(len(moves)),key=scores.__getitem__)
        for i,j in combinations(range(len(moves)),2):
            # Compare early and late tape halves to measure how stable each
            # terminal-win comparison is. No fitting weights depend on this.
            diffs=[y[0]-x[0] for x,y in zip(moves[i]["tapes"],moves[j]["tapes"])]
            n=len(diffs)//2
            pre,post=mean(diffs[:n]),mean(diffs[n:])
            pred=scores[j]-scores[i]
            obs[name].append((pre,post,pred,selected==j and i==0 and pred>=margin))
    def metrics(rows):
        informed=[(a,b) for a,b,_,_ in rows if a and b]
        changed=[(a,b) for a,b,_,c in rows if c]
        return dict(pairs=len(rows),agree_in_nonzero_halves=sum(a*b>0 for a,b in informed),
                    nonzero_halves=len(informed),mean_prediction_error=mean((x-(a+b)/2)**2 for a,b,x,_ in rows),
                    reranks=len(changed),rerank_split_lift=[mean(p[i] for p in changed) if changed else None for i in (0,1)])
    return dict(scheduled=dict(sorted(counts.items())),realized=dict(sorted(support.items())),
                held={k:metrics(v) for k,v in sorted(obs.items())})


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--fit",required=True,type=Path)
    p.add_argument("--labels",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    f=json.loads(a.fit.read_text())
    if sha256(a.labels.read_bytes()).hexdigest()!=f["dataset_sha256"]:
        raise ValueError("Unexpected labels")
    with gzip.open(a.labels,"rt") as s:rows=json.load(s)
    r=report(rows,f["coefficients"],f["margin"])
    r["dataset_sha256"]=f["dataset_sha256"]
    save(a.output,r)
    print(r["held"],flush=True)


if __name__=="__main__":
    main()
