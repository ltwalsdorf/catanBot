"""Reconstruct the frozen candidate schedule, fitting and event-coupled theft results."""
import argparse
from collections import Counter
from statistics import pvariance
import json
from pathlib import Path

from audit_coverage_first_rank import read
from train_planning_v2 import save
import train_event_coupled_rank as t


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
    pairing={k:Counter() for k in t.ARMS}
    variance={k:[] for k in t.ARMS}
    for f,rows in z.items():
        n=0
        seen=set()
        for a,b in zip(rows,jobs[f],strict=True):
            p=a["position"]
            ident=(a["seed"],a["seat"],a["strict"])
            start=(((a["seed"]*4+a["seat"])*2+int(a["strict"]))*20000+p["step"])*32
            count=t.FIT_TAPES if f=="fit" else t.TAPES
            names=set(t.ARMS if f=="fit" else ("legacy",))
            if (ident in seen or {**a,"position":{k:v for k,v in p.items() if k not in ("tapes","outcomes")}}!=b
                or p["tapes"]!=list(range(start,start+count)) or set(p["outcomes"])!=names):
                raise ValueError("Wrong paired schedule")
            seen.add(ident)
            for mode,outcomes in p["outcomes"].items():
                changes=[]
                for key,pair in zip(p["tapes"],outcomes,strict=True):
                    if len(pair)!=2:
                        raise ValueError("Missing branch")
                    seq=[]
                    for w,end,events in pair:
                        indices={tuple(e):j for j,e in enumerate(events)}
                        if (w not in (0,1) or end<p["turn"] or len(indices)!=len(events) or
                            any(not p["turn"]<=turn<=end or not 0<=seat<4 or cause not in (0,1)
                                for turn,seat,cause in indices) or
                            [x[0] for x in indices]!=sorted(x[0] for x in indices)):
                            raise ValueError("Invalid terminal result or theft key")
                        seq.append(indices)
                    if f=="fit":
                        common=seq[0].keys()&seq[1].keys()
                        pairing[mode]["all_events"]+=len(seq[0])+len(seq[1])
                        pairing[mode]["matched_events"]+=len(common)
                        pairing[mode]["matched_at_different_cursor"]+=sum(seq[0][k]!=seq[1][k] for k in common)
                        changes.append(pair[1][0]-pair[0][0])
                    n+=2
                if f=="fit":
                    variance[mode].append(pvariance(changes))
        checked[f]=n
    if any(t.train(z["fit"],k)!=models[k] for k in t.ARMS):
        raise ValueError("Fit-only weights not reproduced")
    hold=t.metrics(z["hold"],models)
    if hold!=r["hold"] or t.ready(hold)!=r["diagnostic_pass"]:
        raise ValueError("Wrong policy results")
    errors={}
    for q in (False,True):
        rows=[r["position"] for r in z["hold"] if r["strict"]==q]
        errors[str(q).lower()]={k:sum((t.predict(models[k],p["x"])-t.target(p,"legacy"))**2 for p in rows)/len(rows)
                                for k in t.ARMS}
    return dict(board_disjoint=True,cross_family=True,terminal_branches=checked,legacy_held_effect_mse=errors,
                fit_pairing=pairing,fit_mean_effect_variance={k:sum(v)/len(v) for k,v in variance.items()})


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
