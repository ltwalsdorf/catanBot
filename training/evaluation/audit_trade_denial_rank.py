"""Audit the paired incoming response dataset and the two frozen feature sets."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from audit_coverage_first_rank import read
from train_expert_disagreement import predict
from train_planning_v2 import save
from train_trade_denial_rank import (BASE,DIRECTIONS,FEATURES,TAPES,compact,comparisons,
                                       fit_models,gate,ready,core)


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
                    or sorted(p)!=["actions","offer","step","turn","x"] or len(p["x"])!=len(FEATURES)
                    or not np.isfinite(p["x"]).all() or not 0<=p["step"]<20000
                    or p["offer"][1]!=r["seat"] or p["offer"][0]==r["seat"]):
                    raise ValueError("Invalid outcome-free incoming decision")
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
    for key,names in (("compact",BASE),("context",FEATURES)):
        if models[key]["features"]!=list(names) or models[key]["directions"]!=list(DIRECTIONS) or models[key]["threshold"]!=.02:
            raise ValueError("Frozen schema differs")
        for v in ("center","scale","weights"):
            np.testing.assert_allclose(models[key][v],fetched[key][v],rtol=0,atol=1e-10)
    for f,rows in labels.items():
        if len(rows)!=len(selected[f]):
            raise ValueError("Selected/labelled total differs")
        for r,pre in zip(rows,selected[f],strict=True):
            p=r["position"]
            recovered={**r,"position":{k:v for k,v in p.items() if k not in ("tapes","rollouts","trade_closed","paid_construction")}}
            if recovered!=pre:
                raise ValueError("Label is outside frozen selection")
            k=((r["seed"]*4+r["seat"])*20000+p["step"])*16
            if len(p["rollouts"])!=TAPES or p["tapes"]!=list(range(k,k+TAPES)):
                raise ValueError("Incomplete matched future list")
            if any(len(pair)!=2 or any(w not in (0,1) or end<p["turn"] for w,end in pair)
                   for pair in p["rollouts"]):
                raise ValueError("Invalid terminal record")
            if len(p["trade_closed"])!=TAPES or any(len(q)!=2 or any(x not in (0,1) for x in q)
                                                       for q in p["trade_closed"]):
                raise ValueError("Invalid negotiated closure record")
            for j,(kind,_) in enumerate(p["actions"]):
                if kind=="reject" and any(pair[j] for pair in p["trade_closed"]):
                    raise ValueError("Reject cannot close a deal involving this focal respondent")
            y=np.asarray(p["paid_construction"])
            if y.shape!=(TAPES,2,2,4) or y.dtype.kind!="i" or (y<0).any():
                raise ValueError("Invalid paid construction record")
            result["terminal_branches"]+=2*TAPES
        if comparisons(rows,models)!=report[f]:
            raise ValueError("Frozen results do not reproduce")
    if ready(report["hold"])!=report["diagnostic_pass"]:
        raise ValueError("Diagnostic disposition does not reproduce")
    result["held_by_direction"]={d:comparisons([r for r in labels["hold"] if r["direction"]==d],models)
                                 for d in DIRECTIONS}
    result["held_closure"]={}
    for tag,strict in (("ordinary",False),("strict",True)):
        result["held_closure"][tag]={}
        for direction in DIRECTIONS:
            rows=[r for r in labels["hold"] if r["strict"]==strict and r["direction"]==direction]
            pairs=[p for r in rows for p in r["position"]["trade_closed"]]
            result["held_closure"][tag][direction]=dict(positions=len(rows),futures=len(pairs),
                closures=[sum(pair[j] for pair in pairs) for j in range(2)])
            y=np.asarray([p for r in rows for p in r["position"]["paid_construction"]])
            result["held_closure"][tag][direction]["construction_order"]=["city","settlement","road","buy"]
            result["held_closure"][tag][direction]["paid_construction"]={
                "focal":y.sum(axis=0)[:,0,:].tolist(), "maker":y.sum(axis=0)[:,1,:].tolist()} if len(y) else None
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
            cell[0]+=total if predict(models["context"],p["x"])>=.02 else 0
            cell[1]+=total if predict(models["compact"],c["x"])>=.02 else 0
            cell[2]+=total
            cell[3]+=TAPES
        x=np.asarray(list(records.values()))
        n=len(x)
        draws=x[np.random.default_rng(33647317).integers(n,size=(4096,n))].sum(axis=1)
        valid=draws[:,3]>0
        result["held_by_regime"][tag]={"order":["context","compact","always_alternate"],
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
    result=audit(r,c,z,m)
    p=a.report.with_name("preflight.json")
    if p.exists():
        abandoned=json.loads(p.read_text())
        original,selected=core.schedule(c)
        original["preassigned"]=list(DIRECTIONS)
        if (abandoned["census_sha256"]!=r["census_sha256"] or
                abandoned["gate"]!=original or set(original["directions"])==set(DIRECTIONS)
                or abandoned["opened_terminal_rollouts"] or abandoned["diagnostic_pass"]):
            raise ValueError("Original count-only preflight does not reproduce")
        result["count_only_preflight_reproduced"]=True
    save(a.out,result)


if __name__=="__main__":
    main()
