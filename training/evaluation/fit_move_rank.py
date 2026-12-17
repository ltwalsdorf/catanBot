"""Fit a regularized pairwise action ranker; report board-disjoint audit."""
from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from train_planning_v2 import save


def arrays(rows):
    x,y,w=[],[],[]
    for r in rows:
        if not (p:=r["position"]):
            continue
        a=p["actions"]
        pairs=list(combinations(a,2))
        for first,second in pairs:
            x.append(np.subtract(second["features"],first["features"]))
            early,late=np.array(first["tapes"]),np.array(second["tapes"])
            y.append(np.mean(late[:,0]-early[:,0]+.055*np.clip(late[:,2]-early[:,2],-4,4)))
            w.append(1/len(pairs))
    return np.asarray(x),np.asarray(y),np.asarray(w)


def fit(rows):
    x,y,w=arrays([r for r in rows if r["fold"]=="fit"])
    hx,hy,hw=arrays([r for r in rows if r["fold"]=="hold"])
    if not len(x) or not len(hx):
        raise ValueError("Missing board-disjoint fit or audit positions")
    scale=np.maximum(np.sqrt(np.average(x*x,axis=0,weights=w)),.19)
    z=x/scale
    W=w/w.sum()
    beta=np.linalg.solve((z.T*W)@z+.12*np.eye(z.shape[1]),z.T@(W*y))/scale
    sel={"owned_economy":{"choices":0,"terminal_gain":0.,"tape_halves":[0.,0.]},"incoming_trade":{"choices":0,"terminal_gain":0.,"tape_halves":[0.,0.]}}
    changes=Counter()
    for r in rows:
        if r["fold"]!="hold" or not (p:=r["position"]):continue
        a=p["actions"]
        scores=[beta@q["features"] for q in a]
        j=int(np.argmax(scores))
        if j==0 or scores[j]-scores[0]<.065:continue
        target="incoming_trade" if r["target"]=="trade" else "owned_economy"
        delta=np.asarray(a[j]["tapes"])[:,0]-np.asarray(a[0]["tapes"])[:,0]
        d=sel[target]
        changes[a[0]["action"][0]+"->"+a[j]["action"][0]]+=1
        d["choices"]+=1;d["terminal_gain"]+=float(delta.mean())
        intervals=np.array_split(delta,2)
        for i,h in enumerate(intervals):
            d["tape_halves"][i]+=float(h.mean())
    for d in sel.values():
        n=d["choices"]
        if n:
            d["terminal_gain"]/=n
            d["tape_halves"]=[u/n for u in d["tape_halves"]]
    return dict(coefficients=np.round(beta,8).tolist(),margin=.065,
                fit_pairs=len(x),held_pairs=len(hx),held_error=float(np.average((hx@beta-hy)**2,weights=hw)),
                held_neutral_error=float(np.average(hy**2,weights=hw)),
                held_sign_accuracy=float(np.average(np.sign(hx@beta)==np.sign(hy),weights=hw)),
                held_changes=dict(changes),held_choice_outcomes=sel)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    z=a.report.with_suffix(".labels.json.gz")
    report=json.loads(a.report.read_text())
    if sha256(z.read_bytes()).hexdigest()!=report["raw_sha256"]:raise ValueError("Dataset mismatch")
    with gzip.open(z,"rt") as stream:rows=json.load(stream)
    board_sets=[{r["seed"] for r in rows if r["fold"]==f} for f in ("fit","hold")]
    assert not board_sets[0]&board_sets[1]
    out=fit(rows)
    out.update(dataset_sha256=report["raw_sha256"],features=report["meta"]["features"],
               board_counts=[len(s) for s in board_sets],diagnostic_only=True)
    save(a.output,out)
    print(out["fit_pairs"],out["held_pairs"],out["held_choice_outcomes"],flush=True)


if __name__=="__main__":
    main()
