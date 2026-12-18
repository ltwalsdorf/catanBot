"""Reconstruct the frozen candidate schedule, fitting and public-friction ranker results."""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit_coverage_first_rank import read
from train_planning_v2 import save
import train_public_friction_rank as t


def audit(r,c,plan,z=None,models=None):
    m=r["meta"]
    for f,shift in (("fit",0),("hold",2000)):
        expected=Counter((m["seed"]+shift+i,i%6,s,b) for i in range(m["boards"]) for b in (False,True) for s in range(4))
        if Counter(tuple(row[k] for k in ("seed","order","seat","strict")) for row in c[f])!=expected:
            raise ValueError("Wrong board, seat or order coverage")
        for row in c[f]:
            for kind,p in row["menus"].items():
                a,b=(j[0] for j in p["actions"])
                if a==b or kind!=a+">"+b or not {a,b}<=set(t.KINDS) or set(p)!={"step","turn","actions","x","history"}:
                    raise ValueError("Invalid action contrast")
                h=p["history"]
                if len(h)!=4 or any(type(x) is not int or x<0 for x in h) or h[1]>h[0] or h[3]>h[2]:
                    raise ValueError("Impossible public history exposure")
    gate,jobs=t.schedule(c)
    support={k:t.support(rows) for k,rows in jobs.items()}
    covered=bool(jobs) and all(x["nonempty"]>=12 and x["expensive"]>=6 and x["distinct"]>=5
                               for cells in support.values() for x in cells.values())
    if jobs!=plan or gate!=r["gate"] or support!=r["history_support"] or covered!=r["labelled"]:
        raise ValueError("Frozen coverage rule did not reproduce")
    checked={}
    if not covered:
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
    if t.train(z["fit"])!=models:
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
