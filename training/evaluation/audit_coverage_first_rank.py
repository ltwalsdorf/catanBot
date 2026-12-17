"""Audit label-free sampling, exact replay linkage and paired frozen comparisons."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from train_coverage_first_rank import FEATURES,EXPLICIT,KINDS,schedule,ridge_fit,metrics,TAPES,passes
from train_expert_disagreement import predict
from train_planning_v2 import save


def read(path,expected,compressed=False):
    b=path.read_bytes()
    if sha256(b).hexdigest()!=expected:
        raise ValueError("Artifact checksum differs")
    return json.loads(gzip.decompress(b) if compressed else b)


def audit(report,census,labelled=None,model=None):
    if set(census)!={"fit","hold"}:
        raise ValueError("Wrong census partitions")
    for key,offset in (("fit",0),("hold",2000)):
        rows=census[key]
        seed=report["meta"]["seed"]+offset
        count=report["meta"]["boards"]
        actual=Counter((r["seed"],r["seat"],r["order"],r["strict"]) for r in rows)
        expected=Counter((seed+i,s,i%6,b) for i in range(count) for s in range(4) for b in (False,True))
        if actual!=expected:
            raise ValueError("Expected complete, separate board, seat and order rotations")
        for row in rows:
            for d,item in row["menus"].items():
                if sorted(item)!=["actions","step","turn","x"]:
                    raise ValueError("Outcomes cannot appear in coverage selection")
                a,b=(x[0] for x in item["actions"])
                if (a==b or a not in KINDS or b not in KINDS or d!=a+">"+b
                    or not 0<=item["step"]<20000 or len(item["x"])!=len(FEATURES)
                    or not np.isfinite(item["x"]).all() or not any(abs(x)>1e-7 for x in item["x"][EXPLICIT])):
                    raise ValueError("Invalid observable action contrast")
    gate,chosen=schedule(census)
    if gate!=report["gate"] or bool(chosen)!=report["opened_terminal_rollouts"]:
        raise ValueError("Coverage decision did not reproduce")
    result=dict(board_disjoint=True,balanced=True,label_free_gate=True,
                directions=gate["directions"],total_continuations=0)
    if not chosen:
        if labelled is not None or model is not None or report["diagnostic_pass"]:
            raise ValueError("Terminal data collected despite unsuccessful preflight")
        return result
    if model is None or labelled is None or set(labelled)!=set(chosen):
        raise ValueError("Missing frozen model or labels")
    if model["features"]!=list(FEATURES) or model["directions"]!=gate["directions"] or model["threshold"]!=.02:
        raise ValueError("Unexpected frozen configuration")
    estimate=ridge_fit(labelled["fit"])
    for k in ("center","scale","weights"):
        np.testing.assert_allclose(model[k],estimate[k],atol=1e-10,rtol=0)
    for fold in ("fit","hold"):
        if len(chosen[fold])!=len(labelled[fold]):
            raise ValueError("Wrong number of terminal labels")
        for observed,expected in zip(labelled[fold],chosen[fold],strict=True):
            p=observed["position"]
            if {**observed,"position":{k:v for k,v in p.items() if k not in ("tapes","rollouts")}}!=expected:
                raise ValueError("Label does not match the outcome-free schedule")
            base=((observed["seed"]*4+observed["seat"])*20000+p["step"])*16
            if p["tapes"]!=list(range(base,base+TAPES)) or len(p["rollouts"])!=TAPES:
                raise ValueError("Invalid matched future specification")
            if any(len(pair)!=2 or any(w not in (0,1) or t<p["turn"] for w,t in pair) for pair in p["rollouts"]):
                raise ValueError("Invalid terminal continuation")
            result["total_continuations"]+=2*TAPES
        if metrics(labelled[fold],model)!=report[fold]:
            raise ValueError("Frozen summary does not reproduce")
    result["held_by_direction"]={d:metrics([r for r in labelled["hold"] if r["direction"]==d],model)
                                  for d in gate["directions"]}
    result["held_by_regime"]={}
    for tag,strict in (("ordinary",False),("strict",True)):
        records={r["seed"]:[0,0,0] for r in census["hold"]}
        for r in labelled["hold"]:
            if r["strict"]!=strict:
                continue
            p=r["position"]
            total=sum(b[0]-a[0] for a,b in p["rollouts"])
            cell=records[r["seed"]]
            cell[0]+=total if predict(model,p["x"])>=model["threshold"] else 0
            cell[1]+=total
            cell[2]+=TAPES
        b=np.asarray(list(records.values()))
        n=len(b)
        sums=b[np.random.default_rng(33147312).integers(n,size=(4096,n))].sum(axis=1)
        valid=sums[:,2]>0
        result["held_by_regime"][tag]=dict(order=["frozen_ranker","always_alternate"],
                bootstrap_95=np.quantile(sums[valid,:2]/sums[valid,2:],[.025,.975],axis=0).T.tolist()
                if valid.any() else None)
    if passes(report["hold"])!=report["diagnostic_pass"]:
        raise ValueError("Diagnostic decision did not reproduce")
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    r=json.loads(args.report.read_text())
    c=read(args.report.with_suffix(".census.json.gz"),r["census_sha256"],True)
    if r["opened_terminal_rollouts"]:
        m=read(args.report.with_suffix(".model.json"),r["model_sha256"])
        z=read(args.report.with_suffix(".rollouts.json.gz"),r["rollout_sha256"],True)
    else:
        m=z=None
    save(args.out,audit(r,c,z,m))


if __name__=="__main__":
    main()
