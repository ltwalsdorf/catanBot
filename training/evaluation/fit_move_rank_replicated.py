"""Fit terminal and near-term move values separately from paired tapes."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import combinations
import gzip
import json
from pathlib import Path

import numpy as np
from train_planning_v2 import save

RIDGE=.075
BLEND=.035
MARGIN=.065


def tape_pairs(rows):
    for row in rows:
        if not (pos:=row["position"]):
            continue
        actions=pos["actions"]
        n=len(actions)*(len(actions)-1)//2
        for a,b in combinations(actions,2):
            left,right=np.asarray(a["tapes"]),np.asarray(b["tapes"])
            y=np.stack((right[:,0]-left[:,0],np.clip(right[:,2]-left[:,2],-4.,4.)),axis=1)
            yield np.subtract(b["features"],a["features"]), y, 1/n


def fit(fit_rows,held):
    chunk=list(tape_pairs(fit_rows))
    test=list(tape_pairs(held))
    if not chunk or not test:
        raise ValueError("Missing fit or audit examples")
    x=np.stack([t[0] for t in chunk])
    w=np.asarray([t[2] for t in chunk])
    scale=np.maximum(.20,np.sqrt(np.average(x*x,axis=0,weights=w)))
    z=x/scale
    # Sample reliability comes from individual paired outcomes. Bound weight
    # variation so a lucky all-tie sample cannot dominate the fit.
    weights=np.array([mass*len(y)/(len(y)+6)/(.18+min(.65,float(np.var(y[:,0]))))
                      for _,y,mass in chunk])
    weights/=weights.sum()
    labels=np.stack([np.mean(y,axis=0) for _,y,_ in chunk])
    beta=np.linalg.solve((z.T*weights)@z+RIDGE*np.eye(z.shape[1]),z.T@(weights[:,None]*labels))/scale[:,None]
    test_x=np.stack([t[0] for t in test])
    test_y=np.stack([t[1].mean(axis=0) for t in test])
    test_w=np.asarray([t[2] for t in test])
    errors=np.average((test_x@beta-test_y)**2,axis=0,weights=test_w)
    neutral=np.average(test_y**2,axis=0,weights=test_w)
    coef=beta[:,0]+BLEND*beta[:,1]
    results={"owned_economy":{"choices":0,"terminal_gain":0.,"tape_halves":[0.,0.],"near_gain":0.},
             "incoming_trade":{"choices":0,"terminal_gain":0.,"tape_halves":[0.,0.],"near_gain":0.}}
    counts=Counter()
    for r in held:
        if not (p:=r["position"]):
            continue
        a=p["actions"]
        values=[coef@q["features"] for q in a]
        i=int(np.argmax(values))
        if i==0 or values[i]-values[0]<MARGIN:
            continue
        d=results["incoming_trade" if r["target"]=="trade" else "owned_economy"]
        y=np.subtract(a[i]["tapes"],a[0]["tapes"])
        d["choices"]+=1
        d["terminal_gain"]+=float(y[:,0].mean())
        d["near_gain"]+=float(y[:,2].mean())
        for j,v in enumerate(np.array_split(y[:,0],2)):
            d["tape_halves"][j]+=float(v.mean())
        counts[a[0]["action"][0]+"->"+a[i]["action"][0]]+=1
    for d in results.values():
        n=d["choices"]
        if n:
            d["terminal_gain"]/=n
            d["near_gain"]/=n
            d["tape_halves"]=[x/n for x in d["tape_halves"]]
    return dict(coefficients=coef.round(8).tolist(),terminal_coefficients=beta[:,0].round(8).tolist(),
                short_coefficients=beta[:,1].round(8).tolist(),margin=MARGIN,head_ridge=RIDGE,
                short_blend=BLEND,held_error=float(errors[0]),held_neutral_error=float(neutral[0]),
                held_shorten_error=float(errors[1]),held_shorten_neutral_error=float(neutral[1]),
                fit_pairs=len(chunk),held_pairs=len(test),held_changes=dict(counts),
                held_choice_outcomes=results)


def read(path):
    r=json.loads(path.read_text())
    z=path.with_suffix(".labels.json.gz")
    if sha256(z.read_bytes()).hexdigest()!=r["raw_sha256"]:
        raise ValueError("Unverified label data")
    with gzip.open(z,"rt") as file:
        rows=json.load(file)
    return r,rows


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--older-fit-only",type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    current,rows=read(a.report)
    old=None
    prior=[]
    if a.older_fit_only:
        old,other=read(a.older_fit_only)
        if old["meta"]["features"]!=current["meta"]["features"]:
            raise ValueError("Feature schemas differ")
        if {r["seed"] for r in rows}&{r["seed"] for r in other}:
            raise ValueError("Datasets share boards")
        prior=[r for r in other if r["fold"]=="fit"]
    fit_rows=prior+[r for r in rows if r["fold"]=="fit"]
    held=[r for r in rows if r["fold"]=="hold"]
    assert not ({r["seed"] for r in fit_rows}&{r["seed"] for r in held})
    result=fit(fit_rows,held)
    result.update(features=current["meta"]["features"],dataset_sha256=current["raw_sha256"],
                  older_fit_dataset_sha256=old["raw_sha256"] if old else None,older_fit_sources=len(prior),
                  current_fit_sources=len(fit_rows)-len(prior),held_sources=len(held),diagnostic_only=True)
    save(a.output,result)
    print(result["fit_pairs"],result["held_pairs"],result["held_choice_outcomes"],flush=True)


if __name__=="__main__":
    main()
