"""Reconstruct the frozen candidate schedule, fitting and crossed trade-regime results."""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit_coverage_first_rank import read
from train_planning_v2 import save
import train_crossed_trade_future_rank as t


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
            ti=(((a["seed"]*4+a["seat"])*2+int(a["strict"]))*20000+p["step"])*16
            if (ident in seen or {**a,"position":{k:v for k,v in p.items() if k not in ("tapes","tails")}}!=b
                or p["tapes"]!=list(range(ti,ti+t.TAPES)) or set(p["tails"])!=set(t.TAILS)):
                raise ValueError("Wrong paired schedule")
            seen.add(ident)
            for u,v in zip(p["tails"]["ordinary"],p["tails"]["strict"],strict=True):
                if any(not y[2] and x!=y for x,y in zip(u,v,strict=True)):
                    raise ValueError("Regimes diverged before any conservative veto")
            for tail,tapes in p["tails"].items():
                if len(tapes)!=t.TAPES or any(len(y)!=2 or any(w not in (0,1) or end<p["turn"] or v<0 or (tail=="ordinary" and v) for w,end,v in y)
                                            for y in tapes):
                    raise ValueError("Incomplete paired branch")
                n+=2*len(tapes)
        checked[f]=n
    if any(t.train(z["fit"],k)!=models[k] for k in (*t.TAILS,"pooled")):
        raise ValueError("Weights not reproduced from fit labels")
    hold=t.metrics(z["hold"],models)
    if hold!=r["hold"] or t.ready(hold)!=r["diagnostic_pass"]:
        raise ValueError("Wrong policy results")
    transfer={}
    for tag,b in (("ordinary",False),("strict",True)):
        cells=Counter()
        for r in z["hold"]:
            if r["strict"]!=b: continue
            p=r["position"]
            a,c=[sum(q[1][0]-q[0][0] for q in p["tails"][k]) for k in t.TAILS]
            cells["positions"]+=1
            for u,v in zip(*(p["tails"][k] for k in t.TAILS),strict=True):
                cells["paired_tapes"]+=1
                cells["tapes_any_veto"]+=bool(sum(z[2] for z in v))
                cells["tapes_effect_changed"]+=(u[1][0]-u[0][0])!=(v[1][0]-v[0][0])
            cells["both_positive"]+=a>0 and c>0
            cells["both_negative"]+=a<0 and c<0
            cells["opposite_sign"]+=a*c<0
            cells["tie_in_either"]+=not(a and c)
        transfer[tag]=dict(cells)
    return dict(board_disjoint=True,cross_family=True,terminal_branches=checked,transfer=transfer)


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
