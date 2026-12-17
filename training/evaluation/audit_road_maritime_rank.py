"""Audit the paired road versus maritime trade dataset and the two frozen feature sets."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from audit_coverage_first_rank import read
from train_expert_disagreement import predict
from train_planning_v2 import save
from train_road_maritime_rank import (BASE,DIRECTIONS,FEATURES,TAPES,compact,comparisons,
                                       fit_models,gate,ready)


def audit(report,census,labels=None,models=None):
    m=report["meta"]
    if set(census)!={"fit","hold"}:
        raise ValueError("Expected two partitions")
    for f,offset in (("fit",0),("hold",2000)):
        base=m["seed"]+offset
        actual=Counter((r["seed"],r["order"],r["seat"],r["strict"]) for r in census[f])
        expected=Counter((base+j,j%6,s,b) for j in range(m["boards"]) for s in range(4) for b in (False,True))
        if actual!=expected:
            raise ValueError("Source boards, rivals or seats are not balanced")
        for r in census[f]:
            for d,p in r["menus"].items():
                if (d not in DIRECTIONS or ">".join(k for k,_ in p["actions"])!=d
                    or sorted(p)!=["actions","step","target_sites","turn","x"] or len(p["x"])!=len(FEATURES)
                    or not np.isfinite(p["x"]).all() or not 0<=p["step"]<20000
                    or any(not -1<=v<=1 for v in p["x"][-4:-1])
                    or p["x"][len(BASE)+5] != int(d=="bank>road")
                    or len(p["target_sites"]) != p["x"][len(BASE)]
                    or p["target_sites"] != sorted(set(p["target_sites"]))):
                    raise ValueError("Invalid outcome-free point/maritime contrast")
    before,selected=gate(census)
    if before!=report["gate"] or bool(selected)!=report["opened_terminal_rollouts"]:
        raise ValueError("Gate does not reproduce")
    result=dict(board_disjoint=True,balanced=True,label_free_gate=True,terminal_branches=0)
    if not selected:
        if any((labels,models,report["diagnostic_pass"])):
            raise ValueError("Labels opened without coverage")
        return result
    if not labels or not models or set(labels)!=set(selected):
        raise ValueError("Missing labels or frozen models")
    fetched=fit_models(labels["fit"])
    for key,names in (("compact",BASE),("network",FEATURES)):
        if models[key]["features"]!=list(names) or models[key]["directions"]!=list(DIRECTIONS) or models[key]["threshold"]!=.02:
            raise ValueError("Frozen schema differs")
        for v in ("center","scale","weights"):
            np.testing.assert_allclose(models[key][v],fetched[key][v],rtol=0,atol=1e-10)
    for f,rows in labels.items():
        if len(rows)!=len(selected[f]):
            raise ValueError("Selected/labelled total differs")
        for r,pre in zip(rows,selected[f],strict=True):
            p=r["position"]
            recovered={**r,"position":{k:v for k,v in p.items() if k not in ("tapes","rollouts","construction")}}
            if recovered!=pre:
                raise ValueError("Label is outside frozen selection")
            k=((r["seed"]*4+r["seat"])*20000+p["step"])*16
            if len(p["rollouts"])!=TAPES or p["tapes"]!=list(range(k,k+TAPES)):
                raise ValueError("Incomplete matched future list")
            if any(len(pair)!=2 or any(w not in (0,1) or end<p["turn"] for w,end in pair)
                   for pair in p["rollouts"]):
                raise ValueError("Invalid terminal record")
            if len(p["construction"])!=TAPES:
                raise ValueError("Construction clocks absent")
            for records,outcomes in zip(p["construction"],p["rollouts"],strict=True):
                if len(records)!=2:
                    raise ValueError("Construction record does not match both arms")
                for (settlement,target,port),(_,end) in zip(records,outcomes,strict=True):
                    if (any(t is not None and not p["turn"]<=t<=min(end,p["turn"]+8)
                            for t in (settlement,target,port))
                        or any(t is not None and (settlement is None or t<settlement) for t in (target,port))
                        or (target is not None and not p["target_sites"])):
                        raise ValueError("Invalid actual expansion clock")
            result["terminal_branches"]+=2*TAPES
        if comparisons(rows,models)!=report[f]:
            raise ValueError("Frozen results do not reproduce")
    if ready(report["hold"])!=report["diagnostic_pass"]:
        raise ValueError("Diagnostic disposition does not reproduce")
    result["held_by_direction"]={d:comparisons([r for r in labels["hold"] if r["direction"]==d],models)
                                 for d in DIRECTIONS}
    result["held_expansion"]={}
    for tag,strict in (("ordinary",False),("strict",True)):
        rr=[r for r in labels["hold"] if r["strict"]==strict]
        result["held_expansion"][tag]={}
        for direction in DIRECTIONS:
            rows=[r for r in rr if r["direction"]==direction]
            pairs=[p for r in rows for p in r["position"]["construction"]]
            road=0 if direction=="road>bank" else 1
            result["held_expansion"][tag][direction]=dict(positions=len(rows),futures=len(pairs),
                order=["settlement","road_opened_site","actual_port_discount"],
                road=[sum(pair[road][j] is not None for pair in pairs) for j in range(3)],
                bank=[sum(pair[1-road][j] is not None for pair in pairs) for j in range(3)])
    result["held_by_regime"]={}
    for tag,strict in (("ordinary",False),("strict",True)):
        records={r["seed"]:[0,0,0,0] for r in census["hold"]}
        for row in labels["hold"]:
            if row["strict"]!=strict:
                continue
            p=row["position"]
            c=compact([row])[0]["position"]
            total=sum(b[0]-a[0] for a,b in p["rollouts"])
            cell=records[row["seed"]]
            cell[0]+=total if predict(models["network"],p["x"])>=.02 else 0
            cell[1]+=total if predict(models["compact"],c["x"])>=.02 else 0
            cell[2]+=total
            cell[3]+=TAPES
        x=np.asarray(list(records.values()))
        n=len(x)
        draws=x[np.random.default_rng(33447315).integers(n,size=(4096,n))].sum(axis=1)
        valid=draws[:,3]>0
        result["held_by_regime"][tag]={"order":["network","compact","always_alternate"],
            "bootstrap_95":np.quantile(draws[valid,:3]/draws[valid,3:],[.025,.975],axis=0).T.tolist()
            if valid.any() else None}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    c=read(a.report.with_suffix(".census.json.gz"),r["census_sha256"],True)
    z=m=None
    if r["opened_terminal_rollouts"]:
        z=read(a.report.with_suffix(".rollouts.json.gz"),r["rollout_sha256"],True)
        m=read(a.report.with_suffix(".model.json"),r["model_sha256"])
    save(a.out,audit(r,c,z,m))


if __name__=="__main__":
    main()
