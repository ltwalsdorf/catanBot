"""Reproduce the Ch322 preflight and reconcile frozen three-arm continuations."""
import argparse
from collections import Counter
import json
from pathlib import Path
from math import isfinite

from audit_coverage_first_rank import read
import train_distinct_turn_plans as t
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
                counts.update(q["evidence"])
                for d,p in q["menus"].items():
                    a,b0,c=p["actions"]
                    pre=p["prefix"]
                    tag0=b0[0]+">"+("point" if b0[0]=="bank" else c[0])
                    if (d not in t.DIRECTIONS or tag0!=d or a==b0 or c in pre or pre[0]!=a
                        or pre[-1][0]!="end" or c[0] not in ("city","settlement")
                        or any(z[0] not in t.KINDS for z in pre) or not all(map(isfinite,p["x"]))):
                        raise ValueError("Recorded plan not distinct from deterministic control")
            evidence[f][tag]=dict(counts)
    gate,chosen=t.core.schedule(census)
    if gate!=r["gate"] or bool(chosen)!=r["labelled"]:
        raise ValueError("Frozen coverage control does not reproduce")
    if not chosen:
        if labels or models or r["diagnostic_pass"]:
            raise ValueError("Unsupported terminal data")
        return dict(board_disjoint=True,source_evidence=evidence,terminal_branches=0)
    n=0
    for f,rows in labels.items():
        for p,q in zip(rows,chosen[f],strict=True):
            z=p["position"]
            actual={**p,"position":{k:v for k,v in z.items() if k not in ("tapes","rollouts")}}
            ti=((p["seed"]*4+p["seat"])*20000+z["step"])*16
            if (actual!=q or z["tapes"]!=list(range(ti,ti+t.TAPES)) or len(z["rollouts"])!=t.TAPES or
                any(len(row)!=3 or any(w not in (0,1) or end<z["turn"] for w,end in row) for row in z["rollouts"])):
                raise ValueError("Incomplete or mismatched three-arm continuation")
            n+=3*t.TAPES
    if any(t.fit_pair(labels["fit"],i)!=models[k] for i,k in enumerate(("incumbent","first_only"))):
        raise ValueError("Fit-only weights did not reproduce")
    hold=t.metrics(labels["hold"],models)
    if hold!=r["hold"] or t.ready(hold)!=r["diagnostic_pass"]:
        raise ValueError("Frozen outcome summary did not reproduce")
    return dict(board_disjoint=True,source_evidence=evidence,terminal_branches=n)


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
    result=audit(r,c,z,m)
    pilot=a.report.with_name("pilot.json")
    if pilot.exists() and a.report!=pilot:
        old=json.loads(pilot.read_text())
        pre=read(pilot.with_suffix(".census.json.gz"),old["census_sha256"],True)
        check=audit(old,pre)
        if old["labelled"] or old["meta"]["seed"]!=r["meta"]["seed"] or any(
            c[f][:len(pre[f])]!=pre[f] for f in pre):
            raise ValueError("Expansion did not preserve the original outcome-free pilot")
        result["expanded_without_replacing_pilot"]=True
    save(a.out,result)


if __name__=="__main__":
    main()
