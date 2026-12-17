"""Reproduce the Ch323 preflight and reconcile frozen three-arm continuations."""
import argparse
from collections import Counter
import json
from pathlib import Path
from math import isfinite

from audit_coverage_first_rank import read
import train_adaptive_objective_rank as t
from train_planning_v2 import save


def audit(r,census,labels=None,models=None):
    meta=r["meta"]
    evidence={}
    for f,shift in (("fit",0),("hold",2000)):
        expected=Counter((meta["seed"]+shift+i,i%6,s,b)
                         for i in range(meta["boards"]) for s in range(4) for b in (False,True))
        if Counter(tuple(q[k] for k in ("seed","order","seat","strict")) for q in census[f])!=expected:
            raise ValueError("Missing or repeated source games")
        evidence[f]={}
        for tag,b in (("ordinary",False),("strict",True)):
            counts=Counter()
            for q in census[f]:
                if q["strict"]!=b:
                    continue
                counts.update(q["menus"].keys())
                for d,p in q["menus"].items():
                    a,other=p["actions"]
                    if (d not in t.DIRECTIONS or a[0]==other[0] or a[0] not in t.KINDS
                        or other[0] not in t.KINDS or not all(map(isfinite,p["x"]))):
                        raise ValueError("Invalid distinct economic mode proposal")
            evidence[f][tag]=dict(counts)
    gate,chosen=t.core.schedule(census)
    if gate!=r["gate"] or bool(chosen)!=r["labelled"]:
        raise ValueError("Frozen coverage control does not reproduce")
    if not chosen:
        if labels or models or r["diagnostic_pass"]:
            raise ValueError("Unsupported terminal data")
        return dict(board_disjoint=True,source_evidence=evidence,terminal_branches=0)
    n=0
    edits={}
    for f,rows in labels.items():
        edits[f]={"ordinary":0,"strict":0}
        for p,q in zip(rows,chosen[f],strict=True):
            z=p["position"]
            actual={**p,"position":{k:v for k,v in z.items() if k not in ("tapes","rollouts","second_edits")}}
            ti=((p["seed"]*4+p["seat"])*20000+z["step"])*16
            if (actual!=q or z["tapes"]!=list(range(ti,ti+t.TAPES)) or len(z["rollouts"])!=t.TAPES or
                any(len(row)!=3 or any(w not in (0,1) or end<z["turn"] for w,end in row) for row in z["rollouts"])):
                raise ValueError("Incomplete or mismatched three-arm continuation")
            second=z["second_edits"]
            if len(second)!=t.TAPES or any(x not in (0,1) for x in second):
                raise ValueError("Wrong adaptive branch exposure")
            if any(not e and row[1]!=row[2] for e,row in zip(second,z["rollouts"],strict=True)):
                raise ValueError("Adaptive branch differs on tapes with no second edit")
            edits[f]["strict" if p["strict"] else "ordinary"]+=sum(second)
            n+=3*t.TAPES
    if any(t.fit_pair(labels["fit"],i)!=models[k] for i,k in enumerate(("incumbent","first_only"))):
        raise ValueError("Fit-only weights did not reproduce")
    hold=t.metrics(labels["hold"],models)
    if hold!=r["hold"] or t.ready(hold)!=r["diagnostic_pass"]:
        raise ValueError("Frozen outcome summary did not reproduce")
    return dict(board_disjoint=True,source_evidence=evidence,terminal_branches=n,second_edits=edits)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    c=read(a.report.with_suffix(".census.json.gz"),r["census_sha256"],True)
    z=m=None
    if r["labelled"]:
        z=read(a.report.with_suffix(".rollouts.json.gz"),r["rollouts_sha256"],True)
        m=read(a.report.with_suffix(".model.json"),r["model_sha256"])
    save(a.out,audit(r,c,z,m))


if __name__=="__main__":
    main()
