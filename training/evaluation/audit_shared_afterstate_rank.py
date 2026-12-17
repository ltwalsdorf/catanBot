"""Audit exact integrity of Ch319's fixed choices, outcome pairs and frozen fit."""
import argparse
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path

from audit_coverage_first_rank import read
from train_planning_v2 import save
from train_shared_afterstate_rank import (BUDGET,MARGIN,RIDGE,TAPES,fit,load_manifest,metrics,ready,
                                         select,stable)


def audit(report,plan,jobs,labels,models):
    completed={}
    if set(jobs)!={"fit","hold"} or set(labels)!=set(jobs) or set(models)!={"context","control"}:
        raise ValueError("Incomplete fit/hold data")
    signature={k:[(r["menu_sha256"],r["tapes"][:TAPES]) for r in rows] for k,rows in jobs.items()}
    meta=report["meta"]
    if (meta!=plan["meta"] or stable(signature)!=meta["schedule_sha256"] or
        meta["budget"]!=BUDGET or meta["tapes"]!=TAPES or plan["config"]!={"ridge":RIDGE,"margin":MARGIN}):
        raise ValueError("Budget or schedule changed")
    if {r["seed"] for r in jobs["fit"]}&{r["seed"] for r in jobs["hold"]}:
        raise ValueError("Training and holdout board overlap")
    for f,rows in jobs.items():
        seen=set()
        completed[f]=0
        for r,z in zip(rows,labels[f],strict=True):
            keys=("menu_sha256","seed","seat","strict")
            if (set(z)!=set(keys)|{"tapes","outcomes"} or any(r[k]!=z[k] for k in keys)
                or r["tapes"][:TAPES]!=z["tapes"]):
                raise ValueError("Outcomes outside the exact frozen schedule")
            ident=(z["seed"],z["seat"],z["strict"])
            if ident in seen:
                raise ValueError("Repeated intervention in a single trajectory")
            seen.add(ident)
            k=len(r["position"]["actions"])
            y=z["outcomes"]
            if (len(y)!=TAPES or any(len(t)!=k for t in y) or any(
                type(w) is not int or w not in (0,1) or type(end) is not int or end<r["position"]["turn"]
                for tape in y for w,end in tape)):
                raise ValueError("Missing or incomplete terminal result")
            completed[f]+=k*TAPES
        if plan["positions"][f]!=len(rows) or plan["branches"][f]!=completed[f]:
            raise ValueError("Verified counts differ from frozen plans")
    for k,context in (("control",False),("context",True)):
        if fit(jobs["fit"],labels["fit"],context)!=models[k]:
            raise ValueError("Frozen model does not reproduce on fit-only data")
    # Preserve the specified order for bootstrap model columns after JSON reload.
    m={k:models[k] for k in ("control","context")}
    for i,f in enumerate(("fit","hold")):
        if metrics(jobs[f],labels[f],m,33847319+i)!=report["results"][f]:
            raise ValueError("Frozen ranking metrics do not reproduce")
    if ready(report["results"]["hold"])!=report["diagnostic_pass"]:
        raise ValueError("Disposition does not reproduce")
    replication={}
    for regime in (False,True):
        menu_changes=Counter()
        for r,z in zip(jobs["hold"],labels["hold"],strict=True):
            if r["strict"]!=regime:
                continue
            y=z["outcomes"]
            for j in range(1,len(r["position"]["actions"])):
                dx=[stage[j][0]-stage[0][0] for stage in y]
                a,b=sum(dx[:2]),sum(dx[2:])
                menu_changes["contrasts"]+=1
                menu_changes["nonzero_both"]+=bool(a and b)
                menu_changes["opposite_sign"]+=a*b<0
                menu_changes["same_nonzero_sign"]+=a*b>0
                menu_changes["zero_both"]+=not(a or b)
        replication["strict" if regime else "ordinary"]=dict(menu_changes)
    return {"conditioned_half_replication":replication,"board_disjoint":True,"unchanged_menu_and_tape_schedule":True,"fit_only_weights":True,
            "terminal_branches":completed,"fresh_release_validation_run":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--source",type=Path,default=Path("experiments/challengers/318/census.json"))
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    plan=json.loads(a.report.with_suffix(".plan.json").read_text())
    m=read(a.report.with_suffix(".model.json"),r["model_sha256"])
    labels={k:read(a.report.with_suffix(f".{k}.json.gz"),v,True) for k,v in r["labels"].items()}
    _,menus=load_manifest(a.source)
    out=audit(r,plan,select(menus),labels,m)
    out["report_sha256"]=sha256(a.report.read_bytes()).hexdigest()
    save(a.out,out)


if __name__=="__main__":
    main()
