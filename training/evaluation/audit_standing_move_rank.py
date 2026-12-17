"""Verify balanced standings groups, coverage diagnostics, and terminal pairs."""
import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path

from audit_coverage_first_rank import read
from train_planning_v2 import save
import train_standing_move_rank as t


def audit(r,census,z=None,models=None):
    m=r["meta"]; evidence={}
    for f,shift in (("fit",0),("hold",2000)):
        expected=Counter((m["seed"]+shift+i,i%6,s,b) for i in range(m["boards"]) for s in range(4) for b in (False,True))
        if Counter(tuple(q[k] for k in ("seed","order","seat","strict")) for q in census[f])!=expected:
            raise ValueError("Wrong source board/seat/order balance")
        evidence[f]={}
        for tag,b in (("ordinary",False),("strict",True)):
            e=Counter()
            for q in census[f]:
                if q["strict"]!=b: continue
                e.update(q["evidence"])
                for k,p in q["menus"].items():
                    a,alt=p["actions"]
                    band,obj=k.split(":")
                    if (band not in t.BANDS or obj not in t.OBJECTIVES or a[0]==alt[0]
                        or not {a[0],alt[0]}<=set(t.K) or not all(map(isfinite,p["x"]+p["extra"]))
                        or (p["extra"][0]>=.2)!=(band=="trailing") or p["ordinal"]<1):
                        raise ValueError("Invalid observable standings or economic action")
                    e[f"{band}:{obj}:retained"]+=1
                    e[f"{band}:later_selected_census"]+=p["ordinal"]>1
            evidence[f][tag]=dict(e)
    counts,jobs=t.schedule(census)
    if counts!=r["gate"] or bool(jobs)!=r["labelled"]:
        raise ValueError("Frozen selection not reproduced")
    if not jobs:
        if z or models or r["diagnostic_pass"]:
            raise ValueError("Insufficient preflight but found outcomes")
        return dict(board_disjoint=True,coverage=evidence,terminal_branches=0)
    n=0
    for f,rows in z.items():
        seen=set()
        for p,q in zip(rows,jobs[f],strict=True):
            x=p["position"]
            k=((p["seed"]*4+p["seat"])*20000+x["step"])*16
            if ({**p,"position":{k:v for k,v in x.items() if k not in ("tapes","rollouts")}}!=q
                or x["tapes"]!=list(range(k,k+t.TAPES)) or len(x["rollouts"])!=t.TAPES
                or any(len(y)!=2 or any(w not in (0,1) or end<x["turn"] for w,end in y)
                       for y in x["rollouts"])):
                raise ValueError("Result was not exact scheduled pair")
            identity=(p["seed"],p["seat"],p["strict"])
            if identity in seen:
                raise ValueError("Repeated trajectory")
            seen.add(identity)
            n+=2*t.TAPES
    if any(t.fit_model(z["fit"],k=="context")!=models[k] for k in ("compact","context")):
        raise ValueError("Frozen weights did not reproduce")
    r0=t.metrics(z["hold"],models)
    if r0!=r["hold"] or t.ready(r0)!=r["diagnostic_pass"]:
        raise ValueError("Frozen diagnostic did not reproduce")
    return dict(board_disjoint=True,coverage=evidence,terminal_branches=n)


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
