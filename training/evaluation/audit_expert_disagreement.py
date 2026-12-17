"""Verify expert-disagreement records and quantify board-clustered holdout uncertainty."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from train_expert_disagreement import NAMES, PAID, TAPES, fit, outcomes, predict
from train_planning_v2 import save


def audit(report,model,data):
    pools={k:{r["seed"] for r in group} for k,group in data.items()}
    if pools["fit"] & pools["hold"]:
        raise ValueError("Fit and audit boards overlap")
    trained=fit(data["fit"])
    for k in ("center","scale","weights"):
        np.testing.assert_allclose(model[k],trained[k],atol=1e-10,rtol=0)
    total=0
    for fold,group in data.items():
        tapes=[set(),set()]
        for strict in (False,True):
            rows=[r for r in group if r["strict"]==strict]
            regime="strict" if strict else "ordinary"
            if outcomes(rows,model)!=report[fold][regime]:
                raise ValueError("Frozen policy summary does not reproduce")
            seats=defaultdict(list)
            for row in rows:
                seed,seat=row["seed"],row["seat"]
                seats[seed].append(seat)
                if row["order"]!=(seed-min(pools[fold]))%6:
                    raise ValueError("Unexpected opponent order")
                if not (p:=row["position"]):
                    continue
                a,b=p["actions"]
                if (a==b or any(j[0] not in PAID for j in (a,b)) or len(p["x"])!=len(NAMES)
                    or not np.isfinite(p["x"]).all() or not 0<=p["turn"]<1024):
                    raise ValueError("Invalid funded action menu")
                base=((seed*4+seat)*1024+p["turn"])*16
                if p["tapes"]!=list(range(base,base+TAPES)) or tapes[strict].intersection(p["tapes"]):
                    raise ValueError("Tapes repeated or misallocated")
                tapes[strict].update(p["tapes"])
                if len(p["rollouts"])!=TAPES or any(len(pair)!=2 or any(
                    w not in (0,1) or t<p["turn"] for w,t in pair) for pair in p["rollouts"]):
                    raise ValueError("Missing terminal continuation")
                total+=2*TAPES
            if set(seats)!=pools[fold] or any(sorted(s)!=list(range(4)) for s in seats.values()):
                raise ValueError("Seat allocation is incomplete")
            if len(set(Counter(r["order"] for r in rows).values()))!=1:
                raise ValueError("Opponent order is unbalanced")

    result={}
    for strict in (False,True):
        rows=[r for r in data["hold"] if r["strict"]==strict]
        by_board={b:[0,0,0] for b in pools["hold"]}
        squared=[]; neutral=[]
        for r in rows:
            if not (p:=r["position"]):continue
            d=[b[0]-a[0] for a,b in p["rollouts"]]
            y=sum(d)/TAPES
            score=predict(model,p["x"])
            squared.append((score-y)**2);neutral.append(y*y)
            record=by_board[r["seed"]]
            record[0]+=sum(d) if score>=model["threshold"] else 0
            record[1]+=sum(d)
            record[2]+=TAPES
        b=np.asarray([by_board[k] for k in sorted(by_board)])
        draws=b[np.random.default_rng(32247303).integers(len(b),size=(4096,len(b)))].sum(axis=1)
        valid=draws[:,2]>0
        ranges=np.quantile(draws[valid,:2]/draws[valid,2:],[.025,.975],axis=0).T.tolist() if valid.any() else []
        result["strict" if strict else "ordinary"]=dict(
            rank_mse=float(np.mean(squared)) if squared else None,
            neutral_mse=float(np.mean(neutral)) if neutral else None,
            board_bootstrap_95_intervals=ranges,interval_order=["frozen_ranker","always_expert"],
            conditional_on_disagreement=True)
    return dict(fit_boards=len(pools["fit"]),held_boards=len(pools["hold"]),total_continuations=total,
                held_diagnostics=result)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    report=json.loads(a.report.read_text())
    mod=a.report.with_suffix(".model.json")
    raw=a.report.with_suffix(".rollouts.json.gz")
    if sha256(mod.read_bytes()).hexdigest()!=report["model_sha256"] or sha256(raw.read_bytes()).hexdigest()!=report["raw_sha256"]:
        raise ValueError("Artifact checksum mismatch")
    save(a.out,audit(report,json.loads(mod.read_text()),json.loads(gzip.decompress(raw.read_bytes()))))


if __name__=="__main__":
    main()
