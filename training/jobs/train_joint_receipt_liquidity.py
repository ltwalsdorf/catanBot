"""Propose a legal move from joint two-roll point funding, then learn when to use it."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
from functools import lru_cache

from board import TILES
from simulator import Action,COSTS,covers
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_cross_architecture_proposals as ref
import train_graph_proposal_strata as framework

import train_joint_receipt_rank as receipt
from train_expert_disagreement import predict

SEED=45747000
BOARDS=72
BUCKETS=("liquidity",)
QUOTA={"fit":24,"hold":18}
TAPES={"fit":8,"hold":12}
core=ref.core
label=receipt.label


def census(keys):
    s=core.source(*keys)
    found={}
    for i in range(20000):
        if s.game.winner is not None or found:
            return {**dict(zip(ref.KEYS,keys,strict=True)),"menus":found}
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and not guard and not locked(bot):
            p=receipt.capture(bot,v,a,i)
            if p and receipt.bucket(p)=="liquidity":
                found["liquidity"]=p
        s.advance(a)
    raise ValueError("Unfinished source")


def fit_heads(data):
    heads=ref.fit_heads(data)
    shrunk=deepcopy(data)
    for r in shrunk:
        r["position"]["x"]=[x[:-4] for x in r["position"]["x"]]
    heads["no_odds"]=ref.fit_heads(shrunk)["donor"]
    return heads


def tally(data,heads):
    metrics=framework.metrics(data,heads)
    for strict in (False,True):
        sample=[r["position"] for r in data if r["strict"]==strict]
        full=[predict(heads["donor"],p["x"][1]) for p in sample]
        bare=[predict(heads["no_odds"],p["x"][1][:-4]) for p in sample]
        budget=sum(x>=ref.MARGIN for x in full)
        matched=set(sorted(range(len(sample)), key=lambda i:(-bare[i],i))[:budget])
        c=Counter()
        for i,p in enumerate(sample):
            c["no_odds_edits"]+=bare[i]>=ref.MARGIN
            c["no_odds_matched_edits"]+=i in matched
            for k,z in enumerate(p["rollouts"]):
                c["no_odds"]+=z[2 if bare[i]>=ref.MARGIN else 0][0]
                c["no_odds_matched"]+=z[2 if i in matched else 0][0]
        cell=metrics[str(int(strict))]
        cell["total"].update(c)
        cell["cells"]["liquidity"].update(c)
    return metrics


def gate(m):
    return framework.gate(m) and all(x["total"]["graph"]>=max(x["total"]["no_odds"],
           x["total"]["no_odds_matched"])+2 for x in m.values())


def setup():
    init,pins=framework.setup()
    pins["framework"]=pins.pop("job")
    pins["receipt"]=sha256(Path(receipt.__file__).read_bytes()).hexdigest()
    pins["job"]=sha256(Path(__file__).read_bytes()).hexdigest()
    return init,pins


def configure():
    framework.SEED=SEED
    framework.BOARDS=BOARDS
    framework.BUCKETS=BUCKETS
    framework.QUOTA=QUOTA


def renamed(m):
    def cell(c):
        # Shared control metrics use historic Graph names; this arm has no Graph adviser.
        return {k.replace("graph","funding"):v for k,v in c.items()}
    return {k:dict(total=cell(x["total"]),cells={b:cell(c) for b,c in x["cells"].items()})
            for k,x in m.items()}


def main():
    configure()
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    path=a.output
    path.parent.mkdir(parents=True,exist_ok=True)
    init,pins=setup()
    out=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
             boards=BOARDS,seed=SEED,quota=QUOTA,tapes=TAPES,files={},coverage={},pins=pins,gate=False)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            rows=list(pool.map(census,framework.jobs(fold),chunksize=2))
            out["files"][fold+"_census"]=core.write_raw(path.with_suffix(f".{fold}-census.json.gz"),rows)
            out["coverage"][fold]=framework.coverage(rows)
            selection=framework.select(rows,fold)
            print(fold,out["coverage"][fold],"selected",len(selection),flush=True)
            if not selection:
                out["decision"]=f"{fold}: insufficient independent opportunities"
                break
            data=list(pool.map(label,((r,TAPES[fold]) for r in selection),chunksize=1))
            out["files"][fold+"_labels"]=core.write_raw(path.with_suffix(f".{fold}-labels.json.gz"),data)
            if fold=="fit":
                model=fit_heads(data)
                p=path.with_suffix(".model.json")
                save(p,model)
                out["files"]["model"]=sha256(p.read_bytes()).hexdigest()
            m=tally(data,model)
            out[fold]=renamed(m)
            print(fold,out[fold],flush=True)
            if fold=="hold":
                out["gate"]=gate(m)
                out["decision"]="Queue 1,008-game prospective comparison" if out["gate"] else "No advancement from paired diagnostic"
    save(path,out)


if __name__=="__main__":
    main()
