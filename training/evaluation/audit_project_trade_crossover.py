"""Reproduce the crossover tabulation and cluster uncertainty by source board."""
from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from diagnose_project_trade_crossover import GOALS,METRICS,TAPES,summarize
from train_planning_v2 import save


def audit(rows,report):
    meta=report["meta"]
    if len(rows)!=meta["boards"]*8 or len(rows)!=len({(r["seed"],r["seat"],r["strict_source"]) for r in rows}):
        raise ValueError("Missing source contexts")
    observed={r["seed"] for r in rows}
    if observed!=set(range(meta["seed"],meta["seed"]+meta["boards"])):
        raise ValueError("Wrong fresh seed band")
    bal=Counter((r["goal"],r["order"],r["seat"],r["strict_source"]) for r in rows)
    if len(bal)!=len(GOALS)*6*4*2 or len(set(bal.values()))!=1:
        raise ValueError("Unbalanced source assignment")
    counts=0
    for row in rows:
        if not (p:=row["position"]):continue
        if p["moves"][0][0]==p["moves"][1][0] or p["u"]<.10 or not 0<=p["turn"]<1024:
            raise ValueError("Unqualified proposal")
        base=((row["seed"]*4+row["seat"])*1024+p["turn"])*16
        if p["tapes"]!=list(range(base,base+TAPES)):
            raise ValueError("Unexpected tape allocation")
        a=np.asarray(p["outcomes"])
        if a.shape!=(TAPES,2,2,len(METRICS)) or (a<0).any() or (a[...,0]>1).any():
            raise ValueError("Incomplete or illegitimate continuation")
        counts+=TAPES*2*2
    if counts!=report["continuations"] or summarize(rows)!=report["groups"]:
        raise ValueError("Reported effects are not reproducible")
    board_order=sorted(observed)
    boot=np.random.default_rng(32447305).integers(len(board_order),size=(4096,len(board_order)))
    # Within each board combine both source-history blocks. Their outcomes are
    # correlated; sample boards jointly rather than treating source rows as IID.
    total=np.zeros((len(board_order),len(METRICS)*3+1),dtype=int)
    index={b:i for i,b in enumerate(board_order)}
    strata={}
    for src in (False,True):
        by=np.zeros_like(total)
        for r in rows:
            if r["strict_source"]!=src or not r["position"]:continue
            a=np.asarray(r["position"]["outcomes"]).sum(axis=0)
            d=a[:,1]-a[:,0]
            by[index[r["seed"]]]+=np.r_[d[0],d[1],d[1]-d[0],TAPES]
        total+=by
        strata["strict_source" if src else "ordinary_source"]=by
    strata["both_source_histories"]=total
    result={}
    for name,a in strata.items():
        d=a[boot].sum(axis=1)
        nz=d[:, -1]>0
        if not nz.any():
            result[name]=None
            continue
        q=np.quantile(d[nz,:-1]/d[nz,-1:],[.025,.975],axis=0).T
        v=a.sum(axis=0)
        result[name]=dict(tapes_with_positions=int(v[-1]),effects=v[:-1].reshape((3,-1)).tolist(),
            per_continuation_board_bootstrap95=q.reshape((3,-1,2)).tolist())
    return dict(total_continuations=counts,layouts=["ordinary","strict","strict_minus_ordinary"],
                metrics=METRICS,intervals_condition_on_sampled_positions=True,summary=result)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    x=a.report.with_suffix(".rollouts.json.gz").read_bytes()
    if sha256(x).hexdigest()!=r["raw_sha256"]:raise ValueError("Checksum mismatch")
    save(a.out,audit(json.loads(gzip.decompress(x)),r))


if __name__=="__main__":
    main()
