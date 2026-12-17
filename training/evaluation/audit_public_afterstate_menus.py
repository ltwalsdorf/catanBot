"""Reproduce the unlabelled menu schedule and verify economic feature semantics."""
import argparse
from collections import Counter,defaultdict
import json
from math import isfinite
from pathlib import Path

from audit_coverage_first_rank import read
from collect_public_afterstate_menus import (BANDS,BUILD,FAMILIES,FEATURES,KINDS,QUOTA,
                                              STATE,TAPES,family,schedule,stable)
from train_planning_v2 import save


def audit(report,census,menus):
    if set(menus)!=set(census) or set(census)!={"fit","hold"}:
        raise ValueError("Wrong partitions")
    m=report["meta"]
    if m["features"]!=list(FEATURES) or m["tapes"]!=TAPES or report["terminal_labels"]!=0:
        raise ValueError("Expected an outcome-free manifest")
    checked={}
    for fold,shift in (("fit",0),("hold",2000)):
        expected=Counter((m["seed"]+shift+i,i%6,s,t)
                         for i in range(m["boards"]) for s in range(4) for t in (False,True))
        seen=Counter(tuple(r[k] for k in ("seed","order","seat","strict")) for r in census[fold])
        if seen!=expected:
            raise ValueError("Source assignments are not disjoint and balanced")
        for r in census[fold]:
            for slot,token in r["slots"].items():
                band,k=slot.split(":")
                f=token["families"]
                if (band not in BANDS or k not in FAMILIES or f[0]==k or k not in f[1:]
                    or set(token)!={"step","families","menu_sha256"} or
                    not 0<=token["step"]<20000 or len(f)!=len(set(f)) or not set(f)<=set(FAMILIES)):
                    raise ValueError("Invalid coverage token")
    counts,selected=schedule(census)
    if counts!=report["counts"] or {k:len(v) for k,v in selected.items()}!=report["selected"]:
        raise ValueError("Selection does not reproduce")
    for fold,rows in menus.items():
        seen=set()
        totals=Counter()
        pairs=Counter()
        board_sets=defaultdict(set)
        features_by_slot=defaultdict(set)
        for r,selected_row in zip(rows,selected[fold],strict=True):
            if {k:v for k,v in r.items() if k not in ("position","tapes")}!=selected_row:
                raise ValueError("Menu outside frozen selection")
            p=r["position"]
            tag="strict" if r["strict"] else "ordinary"
            identity=(r["seed"],r["seat"],r["strict"])
            if identity in seen:
                raise ValueError("Multiple sampled menus in one trajectory")
            seen.add(identity)
            band,target=r["slot"].split(":")
            ti=((r["seed"]*4+r["seat"])*20000+r["step"])*16
            if (stable(p)!=r["menu_sha256"] or set(p)!={"step","turn","band","actions"}
                or p["step"]!=r["step"] or p["band"]!=band or r["tapes"]!=list(range(ti,ti+TAPES))):
                raise ValueError("Broken exact menu or tape linkage")
            actions=p["actions"]
            if [family(j["move"][0]) for j in actions]!=r["families"]:
                raise ValueError("Menu choices do not match legal replay token")
            for j in actions:
                kind,args=j["move"]
                x=j["x"]
                if (set(j)!={"move","x"} or kind not in KINDS or len(x)!=len(FEATURES)
                    or not all(isfinite(v) for v in x) or
                    x[:3+len(STATE)]!=actions[0]["x"][:3+len(STATE)]):
                    raise ValueError("Incomparable feature vectors across moves")
                z=dict(zip(FEATURES,x,strict=True))
                if any(z["action_"+k]!=int(k==kind) for k in KINDS):
                    raise ValueError("Action marker mismatch")
                for k in BUILD:
                    if (z["complete_"+k]!=int(k==kind) or
                        z["newly_funded_"+k]!=int(kind!="end" and z["source_funded_"+k]==0
                                                      and z["delta_funded_"+k]==1)):
                        raise ValueError("Incorrect funded/completed marker semantics")
                if kind=="end" and any(z["delta_"+q]!=0 for q in STATE):
                    raise ValueError("Ending turn must not invent afterstate economics")
                if family(kind)==target:
                    features_by_slot[(tag,r["slot"])].add(tuple(z["delta_"+k] for k in STATE))
            s=f"{tag}:{r['slot']}"
            totals[s]+=1
            board_sets[s].add(r["seed"])
            for b in r["families"][1:]:
                pairs[f"{tag}:{r['families'][0]}>{b}"]+=1
        if any(n>QUOTA[fold] for n in totals.values()):
            raise ValueError("Exceeded per-stratum label budget")
        checked[fold]={"menus":len(rows),"alternatives":sum(len(r["position"]["actions"])-1 for r in rows),
                       "potential_terminal_continuations":sum(len(r["position"]["actions"])*TAPES for r in rows),
                       "strata":dict(sorted(totals.items())),"board_counts":{s:len(v) for s,v in sorted(board_sets.items())},
                       "distinct_target_deltas":{":".join(s):len(v) for s,v in sorted(features_by_slot.items())},
                       "directed_pairs":dict(sorted(pairs.items()))}
    return {"balanced_source":True,"board_disjoint":True,"exact_frozen_schedule":True,
            "no_outcome_labels":True,"folds":checked}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    c=read(a.report.with_suffix(".census.json.gz"),r["census_sha256"],True)
    m=read(a.report.with_suffix(".menus.json.gz"),r["menu_sha256"],True)
    save(a.out,audit(r,c,m))


if __name__=="__main__":
    main()
