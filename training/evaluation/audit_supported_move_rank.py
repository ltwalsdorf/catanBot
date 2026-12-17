"""Audit exposure counts and verify replay labels, if they were opened."""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit_coverage_first_rank import read
from train_planning_v2 import save
import train_supported_move_rank as t


def audit(r,rows,model,z=None):
    m=r["meta"]
    expected=Counter((m["seed"]+i,i%6,s,b) for i in range(m["boards"]) for b in (False,True) for s in range(4))
    if Counter(tuple(q[k] for k in ("seed","order","seat","strict")) for q in rows)!=expected:
        raise ValueError("Invalid fresh board, rival or seat rotations")
    if model!=t.train() or m["setup"]!=t.SETUP:
        raise ValueError("Frozen preflight model differs")
    for q in rows:
        counts=q["counts"]
        p=q["sample"]
        if any(not 0<=counts[k]<=counts["menus"] for k in ("supported","compact","gated")) or (
            counts["gated"]>counts["supported"]) or (p is not None)!=(counts["gated"]>0):
            raise ValueError("Outcome-free exposure accounting invalid")
        if p and (not p["choices"][1] or list(t.decide(p["menu"],model)[0])!=p["choices"] or
                  p["key"]!=t.stable(q["seed"],q["seat"],q["strict"],p["menu"]["step"])):
            raise ValueError("Fresh representative is not frozen model's choice")
    counts,yes=t.coverage(rows)
    if counts!=r["exposure"] or yes!=r["labelled"]:
        raise ValueError("Coverage gate failed to reproduce")
    out=dict(balanced_fresh_boards=True,outcome_free_census=True,fit_only_model=True,
             total_neighborhoods=len(model["supports"]),
             independently_supported_neighborhoods=sum(all(q.get(k,{}).get("boards",0)>=t.FLOOR for k in ("False","True"))
                                                       for q in model["supports"].values()),terminal_branches=0)
    if not yes:
        if z or r["diagnostic_pass"]: raise ValueError("Labels opened without coverage")
        return out
    selected=[q for b in (False,True) for q in sorted([q for q in rows if q["strict"]==b and q["sample"]],
                                                     key=lambda q:q["sample"]["key"])[:24]]
    for a,b in zip(z,selected,strict=True):
        p=b["sample"]
        k=((b["seed"]*4+b["seat"])*20000+p["menu"]["step"])*16
        if (a["choices"]!=p["choices"] or any(a[k]!=b[k] for k in ("seed","seat","strict"))
            or a["step"]!=p["menu"]["step"] or a["tapes"]!=list(range(k,k+t.TAPES))
            or a["ids"]!=sorted(set([0,*a["choices"]])) or len(a["outcomes"])!=t.TAPES
            or any(len(y)!=len(a["ids"]) or any(w not in (0,1) or end<p["menu"]["turn"] for w,end in y)
                   for y in a["outcomes"])):
            raise ValueError("Incomplete or mismatched scheduled terminal branch")
        out["terminal_branches"]+=len(a["ids"])*t.TAPES
    summaries=t.summaries(z)
    yes=all(all(h["gated"]>h["anchor"] and h["gated"]>=h["compact"] for h in x) for x in summaries.values())
    if summaries!=r["hold"] or yes!=r["diagnostic_pass"]:
        raise ValueError("Frozen paired results did not reproduce")
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    c=read(a.report.with_suffix(".census.json.gz"),r["census_sha256"],True)
    m=read(a.report.with_suffix(".model.json"),r["model_sha256"])
    z=read(a.report.with_suffix(".rollouts.json.gz"),r["rollouts_sha256"],True) if r["labelled"] else None
    save(a.out,audit(r,c,m,z))


if __name__=="__main__":
    main()
