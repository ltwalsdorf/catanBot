"""Verify the frozen ranker, terminal records and board-clustered differences."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from train_dual_award_rank import NAMES,TAPES,fit,passes,summarize,support
from train_expert_disagreement import predict
from train_planning_v2 import save


def audit(report,model,data):
    result={}
    total=0
    fitted=fit(data["fit"])
    for k in ("center","scale","weights"):
        np.testing.assert_allclose(model[k],fitted[k],rtol=0,atol=1e-10)
    for fold,boards_key,offset in (("fit","fit",0),("hold","hold",2000)):
        rows=data[fold]
        n=report["meta"][boards_key]
        start=report["meta"]["seed"]+offset
        expected={(seed,s,b,(seed-start)%6) for seed in range(start,start+n)
                  for s in range(4) for b in (False,True)}
        actual=[(r["seed"],r["seat"],r["strict"],r["order"]) for r in rows]
        if set(actual)!=expected or len(actual)!=len(expected):
            raise ValueError("Unbalanced or overlapping source games")
        if Counter(o for _,_,_,o in actual)!=Counter({o:n*8//6 for o in range(6)}):
            raise ValueError("Unbalanced opponent orders")
        for r in rows:
            if not (p:=r["position"]):
                continue
            if tuple(sorted(j[0] for j in p["actions"]))!=("buy","road"):
                raise ValueError("Not a two-route comparison")
            v=p["reach"]
            if v["roads"] not in (1,2) or v["draws"] not in (1,2) or v["knights"]<v["draws"]:
                raise ValueError("Missing award path")
            if len(p["x"])!=len(NAMES) or not np.isfinite(p["x"]).all():
                raise ValueError("Bad public features")
            start_tape=((r["seed"]*4+r["seat"])*1024+p["turn"])*16
            if not 0<=p["turn"]<1024 or p["tapes"]!=list(range(start_tape,start_tape+TAPES)):
                raise ValueError("Incorrect matched-tape schedule")
            if len(p["rollouts"])!=TAPES or len(p["award_first"])!=TAPES:
                raise ValueError("Incomplete matched outcomes")
            for moves,awards in zip(p["rollouts"],p["award_first"],strict=True):
                if len(moves)!=2 or len(awards)!=2:
                    raise ValueError("Missing compared move")
                for (won,t),first in zip(moves,awards,strict=True):
                    if (won not in (0,1) or t<p["turn"] or len(first)!=2
                        or any(x is not None and not p["turn"]<=x<=t for x in first)):
                        raise ValueError("Invalid branch clock or terminal outcome")
            total+=2*TAPES
        if summarize(rows,model)!=report[fold]:
            raise ValueError("Frozen summaries did not reproduce")
        if fold=="hold":
            for tag,strict in (("ordinary",False),("strict",True)):
                records={seed:[0,0,0] for seed in range(start,start+n)}
                for row in rows:
                    if row["strict"]!=strict or not (p:=row["position"]):
                        continue
                    d=sum(b[0]-a[0] for a,b in p["rollouts"])
                    rec=records[row["seed"]]
                    rec[0]+=d if predict(model,p["x"])>=model["threshold"] else 0
                    rec[1]+=d
                    rec[2]+=TAPES
                b=np.asarray(list(records.values()))
                draws=b[np.random.default_rng(33047311).integers(n,size=(4096,n))].sum(axis=1)
                valid=draws[:,2]>0
                result[tag]=dict(order=["frozen_ranker","always_alternate"],
                    paired_board_bootstrap_95=np.quantile(draws[valid,:2]/draws[valid,2:],[.025,.975],axis=0).T.tolist()
                        if valid.any() else None)
    enough=support(report["fit"],report["hold"])
    passed=enough and passes(report["hold"])
    if (enough,passed)!=(report["has_route_support"],report["pass_diagnostic"]):
        raise ValueError("Inconsistent diagnostic disposition")
    return dict(continuations=total,board_disjoint=True,balanced=True,held=result,
                route_support=enough,diagnostic_pass=passed)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    m=a.report.with_suffix(".model.json").read_bytes()
    z=a.report.with_suffix(".rollouts.json.gz").read_bytes()
    if sha256(m).hexdigest()!=r["model_sha256"] or sha256(z).hexdigest()!=r["raw_sha256"]:
        raise ValueError("Archived checksums did not match")
    save(a.out,audit(r,json.loads(m),json.loads(gzip.decompress(z))))


if __name__=="__main__":
    main()
