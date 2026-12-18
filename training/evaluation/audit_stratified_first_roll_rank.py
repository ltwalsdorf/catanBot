"""Reconstruct the frozen candidate schedule, fitting and first-roll stratification results."""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit_coverage_first_rank import read
from train_planning_v2 import save
import train_stratified_first_roll_rank as t


def audit(r,c,plan,z=None,models=None):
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
    for f,rows in z.items():
        n=0
        seen=set()
        for a,b in zip(rows,jobs[f],strict=True):
            p=a["position"]
            ident=(a["seed"],a["seat"],a["strict"])
            start=(((a["seed"]*4+a["seat"])*2+int(a["strict"]))*20000+p["step"])*32
            count=len(t.TOTALS) if f=="fit" else t.TAPES
            names=set(t.ARMS if f=="fit" else ("iid",))
            if (ident in seen or {**a,"position":{k:v for k,v in p.items() if k not in ("tapes","outcomes")}}!=b
                or p["tapes"]!=list(range(start,start+count)) or set(p["outcomes"])!=names):
                raise ValueError("Wrong paired schedule")
            seen.add(ident)
            for mode,outcomes in p["outcomes"].items():
                for i,(key,pair) in enumerate(zip(p["tapes"],outcomes,strict=True)):
                    x=t.TOTALS[i] if mode=="stratified" else next(t.tape(key^0x326D59))
                    if len(pair)!=2 or any(w not in (0,1) or end<p["turn"] or roll not in (None,x)
                                           for w,end,roll in pair):
                        raise ValueError("Invalid outcome or first roll")
                    if mode=="stratified" and x==next(t.tape(key^0x326D59)) and pair!=p["outcomes"]["iid"][i]:
                        raise ValueError("Equivalent futures diverged")
                    n+=2
        checked[f]=n
    if r["meta"]["weights"]!=list(t.WEIGHTS) or sum(t.WEIGHTS)!=36:
        raise ValueError("Incorrect dice probabilities")
    if any(t.train(z["fit"],k)!=models[k] for k in t.ARMS):
        raise ValueError("Fit-only weights not reproduced")
    hold=t.metrics(z["hold"],models)
    if hold!=r["hold"] or t.ready(hold)!=r["diagnostic_pass"]:
        raise ValueError("Wrong policy results")
    errors={}
    for q in (False,True):
        rows=[r["position"] for r in z["hold"] if r["strict"]==q]
        errors[str(q).lower()]={k:sum((t.predict(models[k],p["x"])-t.target(p,"iid"))**2 for p in rows)/len(rows)
                                for k in t.ARMS}
    return dict(board_disjoint=True,cross_family=True,terminal_branches=checked,iid_held_effect_mse=errors)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    c=read(a.report.with_suffix(".census.json.gz"),r["census_sha256"],True)
    plan=read(a.report.with_suffix(".plan.json.gz"),r["plan_sha256"],True)
    z=m=None
    if r["labelled"]:
        z=read(a.report.with_suffix(".rollouts.json.gz"),r["rollouts_sha256"],True)
        m=read(a.report.with_suffix(".model.json"),r["model_sha256"])
    save(a.output,audit(r,c,plan,z,m))


if __name__=="__main__":
    main()
