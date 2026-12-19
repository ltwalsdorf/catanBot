"""Replicate the fitted Ch400 router on a frozen, independent board panel."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from subprocess import check_output

import train_road_goal_commitment as source
from train_planning_v2 import save

SEED=42047000
BOARDS=108
FROZEN=Path("experiments/challengers/400/paired.model.json")
MODEL_SHA="63d093a48c5f8a9c6ab07d69430fe100d3c8a12f7c32976560cfc1366adbbe86"
MIN_GAIN=.015


def hash_bytes(raw):
    return sha256(raw).hexdigest()


def load_panel():
    old=FROZEN.with_suffix("").with_suffix(".json")
    meta=json.loads(old.read_bytes())
    model=FROZEN.read_bytes()
    if hash_bytes(model)!=MODEL_SHA or meta["model_sha256"]!=MODEL_SHA:
        raise ValueError("Wrong frozen router weights")
    reserved=set()
    for name in ("fit","hold"):
        raw=old.with_suffix(f".{name}.json.gz").read_bytes()
        if hash_bytes(raw)!=meta["hashes"][name]:
            raise ValueError("Unexpected source games")
        reserved.update(r["seed"] for r in json.loads(gzip.decompress(raw)))
    if reserved.intersection(range(SEED,SEED+BOARDS)):
        raise ValueError("Replication overlaps the original experiment")
    return json.loads(model),meta


def paired_intervals(rows,model):
    by_style={k:defaultdict(int) for k in ("ordinary","strict","pooled")}
    for r,p in zip(rows,source.assign(rows,model),strict=True):
        d=r["outcomes"][p][0]-r["outcomes"][0][0]
        by_style["strict" if r["strict"] else "ordinary"][r["seed"]]+=d
        by_style["pooled"][r["seed"]]+=d
    result={}
    for k,values in by_style.items():
        vals=list(values.values())
        rng=Random(401)
        den=len(vals)*(8 if k=="pooled" else 4)
        boot=sorted(sum(rng.choices(vals,k=len(vals)))/den for _ in range(8192))
        result[k]={"gain":sum(vals)/den,"lower":boot[204],"upper":boot[7987]}
    return result


def is_replicated(metrics,intervals):
    for s in metrics.values():
        if (s["router_edited_games"]<12 or
                s["router"]-max(s[k] for k in ("anchor","port","production","constant","shuffled_95pct"))
                <MIN_GAIN*s["games"]):
            return False
    return intervals["pooled"]["lower"]>0


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    model,meta=load_panel()
    docs=Path("docs")
    catalog={x["id"]:x for x in json.loads((docs/"bots.json").read_bytes())}
    champ,graph=[(docs/catalog[k]["path"]).read_bytes() for k in (source.prior.CONTROL,"graph-imitation")]
    pins={k:hash_bytes(v) for k,v in dict(champion=champ,graph=graph,
          job=Path(source.__file__).read_bytes(),simulator=Path("simulator.py").read_bytes()).items()}
    if pins!=meta["pins"]:
        raise ValueError("Original policies or simulator changed")
    jobs=[(SEED+i,i%6,s,b) for i in range(BOARDS) for s in range(4) for b in (False,True)]
    with ProcessPoolExecutor(a.workers,initializer=source.prior.base.init,
                             initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        rows=list(pool.map(source.match,jobs,chunksize=3))
    exact=[tuple(r[k] for k in ("seed","order","seat","strict")) for r in rows]
    if exact!=jobs:
        raise ValueError("Incomplete or unbalanced replicated board blocks")
    digest=source.write_raw(a.output.with_suffix(".games.json.gz"),rows)
    result=source.metrics(rows,model)
    intervals=paired_intervals(rows,model)
    report=dict(seed=SEED,boards=BOARDS,games=len(rows)*3,source_model=MODEL_SHA,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins=pins,raw_sha256=digest,results=result,intervals=intervals,
                replicated=is_replicated(result,intervals),published=False)
    save(a.output,report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
