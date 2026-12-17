"""Fit compact matched outcome heads for named two-action plans."""
from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from collect_turn_plan_rank import NAMES
from train_planning_v2 import save

RIDGE=.3
MARGIN=.02


def examples(rows):
    for r in rows:
        if (p:=r["position"]) is None:
            continue
        a=p["arms"]
        macro=a["macro"]
        desired=macro["labels"][0]["second"]
        # Detect a genuine full-plan intervention before any future dice:
        # the first-only arm's second deterministic decision must differ.
        different=[x["second"]!=desired for x in a["first_only"]["labels"]]
        if len(set(different))!=1:
            raise ValueError("Second decision unexpectedly differed across tapes")
        if not different[0]:
            continue
        data=[]
        for m,i,f in zip(macro["labels"],a["incumbent"]["labels"],a["first_only"]["labels"],strict=True):
            data.append([m["win"]-i["win"],m["win"]-f["win"],
                         m["near"]-i["near"],m["near"]-f["near"]])
        yield r,p["features"],np.asarray(data)


def fit(rows):
    x=np.asarray([r[1] for r in rows])
    y=np.asarray([r[2].mean(axis=0) for r in rows])
    c=x.mean(axis=0)
    s=np.maximum(.05,x.std(axis=0))
    z=(x-c)/s
    coef=np.linalg.solve(z.T@z/len(z)+RIDGE*np.eye(z.shape[1]),z.T@y/len(z))
    return dict(center=c.tolist(),scale=s.tolist(),intercept=y.mean(axis=0).tolist(),coefficients=coef.tolist())


def measure(rows,pred=None):
    if not rows:
        return dict(contexts=0,boards=0,edits=0,edited_boards=0)
    tapes=np.stack([r[2] for r in rows])
    y=tapes.mean(axis=1)
    if pred is None:
        chosen=np.ones(len(rows),dtype=bool)
    else:
        chosen=np.min(pred[:,:2],axis=1)>=MARGIN
    selected=tapes[chosen]
    return dict(contexts=len(rows),boards=len({r[0]["seed"] for r in rows}),
        edits=int(chosen.sum()),edited_boards=len({r[0]["seed"] for r,ok in zip(rows,chosen) if ok}),
        outcomes=selected.mean(axis=(0,1)).tolist() if selected.size else None,
        halves=[selected[:,h:h+4,:].mean(axis=(0,1)).tolist() for h in (0,4)] if selected.size else None,
        families=dict(Counter(r[0]["family"] for r,ok in zip(rows,chosen) if ok)),
        neutral_mse=(y*y).mean(axis=0).tolist(),
        mse=None if pred is None else ((pred-y)**2).mean(axis=0).tolist())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    report=json.loads(a.dataset.read_bytes())
    raw=a.dataset.with_suffix(".labels.json.gz").read_bytes()
    if report.get("design")=="disagreement-v1":
        from collect_turn_plan_disagreements import COMPACT
        schema=COMPACT
    else:
        schema=NAMES
    if sha256(raw).hexdigest()!=report["dataset_sha256"] or tuple(report["features"])!=schema:
        raise ValueError("Unverified turn-plan data")
    rows=json.loads(gzip.decompress(raw))
    eligible=list(examples(rows))
    train=[e for e in eligible if e[0]["fold"]=="development"]
    held=[e for e in eligible if e[0]["fold"]=="held"]
    if {e[0]["seed"] for e in train}&{e[0]["seed"] for e in held}:
        raise ValueError("Board overlap")
    out=dict(dataset_sha256=report["dataset_sha256"],features=schema,
        targets=["terminal_vs_incumbent","terminal_vs_first_only","near_vs_incumbent","near_vs_first_only"],
        eligible=len(eligible),sampled=sum(bool(r["position"]) for r in rows),
        dataset_summary={"development":measure(train),"held":measure(held)},
        decision="insufficient distinct second-move cases")
    if len(train)>=20 and len(held)>=8:
        model=fit(train)
        out["fit"]=model
        for strict in (False,True):
            q=[r for r in held if r[0]["strict"]==strict]
            x=np.asarray([r[1] for r in q])
            estimates=((x-model["center"])/model["scale"])@model["coefficients"]+model["intercept"] if q else None
            out["strict" if strict else "ordinary"]=measure(q,estimates)
        ok=True
        for name in ("ordinary","strict"):
            m=out[name]
            ok=ok and m["edited_boards"]>=8 and all(n>p for n,p in zip(m["neutral_mse"][:2],m["mse"][:2]))
            ok=ok and np.min(np.asarray(m["halves"])[:,:2])>0
        out["decision"]="eligible for prospective whole-game test only" if ok else "no demonstrated terminal advantage"
    save(a.output,out)
    print(json.dumps({k:v for k,v in out.items() if k not in ("features","fit")},indent=2))


if __name__=="__main__":
    main()
