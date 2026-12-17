"""Check the board-disjoint short-future results and reproduce both frozen fits."""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit_coverage_first_rank import read
from train_afterstate_persistence import BUILD,BUDGET,TAPES,budget,model,summary
from train_planning_v2 import save
from collect_public_afterstate_menus import stable


def audit(report,census,data,models):
    if set(data)!=set(census) or set(census)!={"fit","hold"} or set(models)!={"family","context"}:
        raise ValueError("Missing partition or model")
    meta=report["meta"]
    if (meta["tapes"]!=TAPES or meta["budget"]!=BUDGET or report["terminal_win_labels"]):
        raise ValueError("This is a checkpoint sample, not a terminal experiment")
    for f,offset in (("fit",0),("hold",2000)):
        expected=Counter((meta["seed"]+offset+i,i%6,s,t) for i in range(meta["boards"])
                         for s in range(4) for t in (False,True))
        actual=Counter(tuple(r[k] for k in ("seed","order","seat","strict")) for r in census[f])
        if expected!=actual:
            raise ValueError("Missing or repeated source game")
    counts,selected=budget(census)
    if counts!=report["counts"]:
        raise ValueError("Outcome-free plan does not reproduce")
    verified={}
    names={"turn","sites","hand","development","funded","paid","score"}
    for f,rows in data.items():
        c=Counter()
        seen=set()
        for r,z in zip(rows,selected[f],strict=True):
            if {k:v for k,v in r.items() if k not in ("position","tapes","branches")}!=z:
                raise ValueError("Sample not assigned in advance")
            p=r["position"]
            ident=(r["seed"],r["seat"],r["strict"])
            if ident in seen or stable(p)!=r["menu_sha256"]:
                raise ValueError("Duplicate trajectory or invalid position")
            seen.add(ident)
            ti=((r["seed"]*4+r["seat"])*20000+r["step"])*16
            if r["tapes"]!=list(range(ti,ti+TAPES)) or len(r["branches"])!=TAPES:
                raise ValueError("Missing paired futures")
            c["menus"]+=1
            for tape in r["branches"]:
                if len(tape)!=len(p["actions"]):
                    raise ValueError("Incomplete candidate evaluation")
                for at_exit,at_next,early in tape:
                    c["branches"]+=1
                    if at_next is None:
                        c["early_terminal"]+=1
                        if early not in (0,1):
                            raise ValueError("Short future without checkpoint must end naturally")
                    elif at_exit is None or early is not None or not at_exit["turn"]<at_next["turn"]:
                        raise ValueError("Wrong checkpoint order")
                    if at_exit is not None and at_exit["turn"]!=p["turn"]+1:
                        raise ValueError("Exit checkpoint does not mark immediate turn end")
                    for snap in (at_exit,at_next):
                        if snap is not None and (set(snap)!=names or len(snap["hand"])!=5 or
                           len(snap["funded"])!=4 or len(snap["paid"])!=len(BUILD) or
                           any(x not in (0,1) for x in snap["funded"])):
                            raise ValueError("Invalid observed focal state")
        verified[f]=dict(c)
        if report["summaries"][f]!=summary(rows,models):
            raise ValueError("Stored measures do not reproduce")
    if any(model(data["fit"],ctx)!=models[k] for k,ctx in (("family",False),("context",True))):
        raise ValueError("Frozen auxiliary model differs from fit")
    return {"unchanged_assignment":True,"exact_menu_replay":True,"fit_only_models":True,
            "checkpoints_verified":verified}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    files={k:read(a.report.with_suffix(f".{k}.json.gz"),hx,True) for k,hx in r["digests"].items()}
    models=read(a.report.with_suffix(".model.json"),r["model_sha256"])
    c=files.pop("census")
    save(a.out,audit(r,c,files,models))


if __name__=="__main__":
    main()
