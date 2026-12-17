"""Evaluate terminal ranking when both trader regimes branch from the same state."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from collect_turn_plan_disagreements import COMPACT
from fit_turn_plan_rank import RIDGE, MARGIN
from train_planning_v2 import save


def data(rows):
    out=[]
    for r in rows:
        if not (p:=r["position"]):
            continue
        order=[p["arms"],p["flipped"]]
        if r["strict"]:
            order.reverse()
        deltas=[]
        for current in order:
            for baseline in ("incumbent","first_only"):
                diff=[a["win"]-b["win"] for a,b in zip(current["macro"]["labels"],
                                                      current[baseline]["labels"],strict=True)]
                if len(diff)!=8 or current[baseline]["plan"]!=order[0][baseline]["plan"]:
                    raise ValueError("Missing or mismatched paired rollout")
                deltas.append(diff)
        if order[0]["macro"]["plan"]!=order[1]["macro"]["plan"]:
            raise ValueError("Changed macro across regimes")
        out.append((r,np.array(p["features"]),np.asarray(deltas).T))
    return out


def fit(items,pooled=False):
    x=np.stack([r[1] for r in items])
    y=np.stack([r[2].mean(axis=0) for r in items])
    if pooled:
        pairs=(y[:,:2]+y[:,2:])/2
        y=np.column_stack((pairs,pairs))
    center=x.mean(axis=0)
    scale=np.maximum(.05,x.std(axis=0))
    z=(x-center)/scale
    w=np.linalg.solve(z.T@z/len(z)+RIDGE*np.eye(z.shape[1]),z.T@y/len(z))
    return dict(center=center.tolist(),scale=scale.tolist(),intercept=y.mean(axis=0).tolist(),coef=w.tolist())


def predict(items,model):
    x=np.stack([r[1] for r in items])
    return ((x-model["center"])/model["scale"])@model["coef"]+model["intercept"]


def compare(rows,p=None):
    y=np.stack([r[2] for r in rows])
    all_means=y.mean(axis=1)
    choose=np.ones(len(y),dtype=bool) if p is None else p.min(axis=1)>=MARGIN
    z=y[choose]
    return dict(contexts=len(rows),edited_positions=len(z),edited_boards=len({r[0]["seed"] for r,ok in zip(rows,choose) if ok}),
        gains=z.mean(axis=(0,1)).tolist() if len(z) else None,
        tape_halves=[z[:,i:i+4,:].mean(axis=(0,1)).tolist() for i in (0,4)] if len(z) else None,
        mse=None if p is None else ((p-all_means)**2).mean(axis=0).tolist(),
        neutral_mse=(all_means**2).mean(axis=0).tolist(),
        sign_flip_counts=((all_means[:,:2]*all_means[:,2:])<0).sum(axis=0).tolist())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    d=json.loads(a.dataset.read_bytes())
    raw=a.dataset.with_suffix(".labels.json.gz").read_bytes()
    if sha256(raw).hexdigest()!=d["dataset_sha256"] or tuple(d["features"])!=COMPACT or d["design"]!="matched-regimes-v1":
        raise ValueError("Wrong dataset")
    rows=data(json.loads(gzip.decompress(raw)))
    train=[r for r in rows if r[0]["fold"]=="development"]
    held=[r for r in rows if r[0]["fold"]=="held"]
    if {r[0]["seed"] for r in train}&{r[0]["seed"] for r in held}:
        raise ValueError("Shared boards")
    r=dict(dataset_sha256=d["dataset_sha256"],features=COMPACT,ridge=RIDGE,margin=MARGIN,
           outcomes=["ordinary_vs_incumbent","ordinary_vs_first_only","strict_vs_incumbent","strict_vs_first_only"],
           sample=dict(development=compare(train) if train else None,held=compare(held) if held else None),
           decision="insufficient development and held support")
    if len(train)>=20 and len(held)>=8:
        r["heads"]={}
        for name,pooled in (("robust",False),("pooled",True)):
            model=fit(train,pooled=pooled)
            r["heads"][name]=dict(model=model,held=compare(held,predict(held,model)))
        m=r["heads"]["robust"]["held"]
        passed=(m["edited_boards"]>=8 and np.min(m["tape_halves"])>0 and
                min(np.asarray(m["neutral_mse"])-m["mse"])>0)
        r["decision"]="eligible for separate prospective whole-game testing only" if passed else "no robust held advantage"
    save(a.output,r)
    print(json.dumps({**r,"heads":{k:v["held"] for k,v in r.get("heads",{}).items()}},indent=2))


if __name__=="__main__":
    main()
