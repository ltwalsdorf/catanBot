"""Check fresh paired outcomes against the fixed schedule and fit-only source."""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit_coverage_first_rank import read
from collect_public_afterstate_menus import stable
from train_planning_v2 import save
from train_regime_robust_rank import CAP,FIT_SHA,evaluate,plan,ready,train
from train_shared_afterstate_rank import TAPES,load_manifest


def audit(r,census,rows,model):
    m=r["meta"]
    expected=Counter((m["seed"]+i,i%6,s,b) for i in range(m["boards"]) for s in range(4) for b in (False,True))
    actual=Counter(tuple(row[k] for k in ("seed","order","seat","strict")) for row in census)
    if actual!=expected or m["cap"]!=CAP or m["tapes"]!=TAPES or m["fit_sha256"]!=FIT_SHA:
        raise ValueError("Unbalanced source or changed budget")
    _,prior=load_manifest(Path("experiments/challengers/318/census.json"))
    if {s[0] for s in actual}&{p["seed"] for fold in prior.values() for p in fold}:
        raise ValueError("Fresh census overlaps past boards")
    counts,selected=plan(census)
    if counts!=r["counts"] or model!=train():
        raise ValueError("Plan or fit does not reproduce")
    n=0
    for (p,z),q in zip(rows,selected,strict=True):
        ti=((p["seed"]*4+p["seat"])*20000+p["step"])*16
        keys=list(range(ti,ti+TAPES))
        k=len(p["position"]["actions"])
        if ({k:v for k,v in p.items() if k not in ("position","tapes")}!=q or
            stable(p["position"])!=p["menu_sha256"] or p["tapes"][:TAPES]!=keys or z["tapes"]!=keys or
            any(p[x]!=z[x] for x in ("menu_sha256","seed","seat","strict")) or len(z["outcomes"])!=TAPES or
            any(len(y)!=k or any(w not in (0,1) or end<p["position"]["turn"] for w,end in y)
                for y in z["outcomes"])):
            raise ValueError("Incomplete continuation or wrong exact legal decision")
        n+=k*TAPES
    a=evaluate(rows,model)
    if a!=r["metrics"] or ready(a)!=r["diagnostic_pass"]:
        raise ValueError("Frozen policy result differs")
    return dict(balanced_source=True,fresh_boards=True,fit_only_model=True,terminal_continuations=n,
                menus=len(rows),diagnostic_pass=ready(a))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    c=read(a.report.with_suffix(".census.json.gz"),r["census_sha256"],True)
    z=read(a.report.with_suffix(".rollouts.json.gz"),r["rollout_sha256"],True)
    m=read(a.report.with_suffix(".model.json"),r["model_sha256"])
    save(a.out,audit(r,c,z,m))


if __name__=="__main__":
    main()
