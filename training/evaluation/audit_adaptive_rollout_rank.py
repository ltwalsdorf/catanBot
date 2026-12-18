"""Reconstruct the frozen candidate schedule, fitting and adaptive rollout budget and held results."""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit_coverage_first_rank import read
from train_planning_v2 import save
import train_adaptive_rollout_rank as t


def audit(r,c,plan,z=None,models=None,pilot=None,budget=None):
    m=r["meta"]
    for f,shift in (("fit",0),("hold",2000)):
        expected=Counter((m["seed"]+shift+i,i%6,s,b) for i in range(m["boards"]) for b in (False,True) for s in range(4))
        if Counter(tuple(row[k] for k in ("seed","order","seat","strict")) for row in c[f])!=expected:
            raise ValueError("Wrong board, seat or order coverage")
        for row in c[f]:
            for kind,p in row["menus"].items():
                a,b=(j[0] for j in p["actions"])
                if a==b or kind!=a+">"+b or not {a,b}<=set(t.KINDS) or set(p)!={"step","turn","actions","x"}:
                    raise ValueError("Invalid control/teacher contrast")
    gate,jobs=t.schedule(c)
    if jobs!=plan or gate!=r["gate"] or bool(jobs)!=r["labelled"]:
        raise ValueError("Frozen coverage rule did not reproduce")
    checked={}
    if not jobs:
        if z or models or r["diagnostic_pass"]:
            raise ValueError("Terminal results when unsupported")
        return dict(board_disjoint=True,cross_family=True,terminal_branches=0)
    if len(pilot)!=len(jobs["fit"]) or t.allocation(pilot)!=budget:
        raise ValueError("Pilot-only allocation differs")
    cells=Counter()
    for q,n in zip(jobs["fit"],budget,strict=True):
        if not t.MIN<=n<=t.MAX:
            raise ValueError("Allocation outside bounds")
        cells[q["direction"],q["strict"]]+=n-t.FLAT
    if any(cells.values()):
        raise ValueError("Unequal fit budget within a cell")
    stage_keys=set()
    for f,rows in (("pilot",pilot),*z.items()):
        count=0
        fold="fit" if f=="pilot" else f
        for i,(a,b) in enumerate(zip(rows,jobs[fold],strict=True)):
            p=a["position"]
            start=(((a["seed"]*4+a["seat"])*2+int(a["strict"]))*20000+p["step"])*32
            offset={"pilot":0,"fit":t.PILOT,"hold":16}[f]
            n={"pilot":t.PILOT,"fit":max(t.FLAT,budget[i]) if f=="fit" else 0,"hold":t.TAPES}[f]
            expected=list(range(start+offset,start+offset+n))
            if ({**{k:v for k,v in a.items() if k!="adaptive_n"},
                 "position":{k:v for k,v in p.items() if k not in ("tapes","outcomes")}}!=b
                or p["tapes"]!=expected or stage_keys.intersection(expected) or len(p["outcomes"])!=n
                or a.get("adaptive_n")!=(budget[i] if f=="fit" else None)):
                raise ValueError("Wrong paired schedule or overlapping pilot")
            stage_keys.update(expected)
            for pair in p["outcomes"]:
                if len(pair)!=2 or any(w not in (0,1) or end<p["turn"] for w,end in pair):
                    raise ValueError("Incomplete terminal result")
                count+=2
        checked[f]=count
    if any(t.train(z["fit"],k)!=models[k] for k in t.ARMS):
        raise ValueError("Fit-only weights not reproduced")
    hold=t.metrics(z["hold"],models)
    if hold!=r["hold"] or t.ready(hold)!=r["diagnostic_pass"]:
        raise ValueError("Wrong policy results")
    errors={}
    for q in (False,True):
        rows=[r["position"] for r in z["hold"] if r["strict"]==q]
        errors[str(q).lower()]={k:sum((t.predict(models[k],p["x"])-t.target(p))**2 for p in rows)/len(rows)
                                for k in t.ARMS}
    return dict(board_disjoint=True,cross_family=True,terminal_branches=checked,iid_held_effect_mse=errors,fit_budget_per_arm=sum(budget),allocation=dict(Counter(budget)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    c=read(a.report.with_suffix(".census.json.gz"),r["census_sha256"],True)
    plan=read(a.report.with_suffix(".plan.json.gz"),r["plan_sha256"],True)
    z=m=pilot=budget=None
    if r["labelled"]:
        z=read(a.report.with_suffix(".rollouts.json.gz"),r["rollouts_sha256"],True)
        m=read(a.report.with_suffix(".model.json"),r["model_sha256"])
        pilot=read(a.report.with_suffix(".pilot.json.gz"),r["pilot_sha256"],True)
        budget=json.loads(a.report.with_suffix(".allocation.json").read_text())
    save(a.output,audit(r,c,plan,z,m,pilot,budget))


if __name__=="__main__":
    main()
