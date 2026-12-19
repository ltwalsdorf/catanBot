"""Replicate Ch405's exact fixed commitment on independent matched boards."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from subprocess import check_output

import train_executed_build_package as policy
from train_planning_v2 import save

SEED=42547000
BOARDS=144
SOURCE=Path("experiments/challengers/405/paired.json")
JOB_SHA="4cf607dfa6771306dd50bbdb4ab40322c9fdd352d8c3f22226bfbb850d206156"
RULES={"min_win_gain":.015,"must_beat_first_only":True,"pooled_lower_gt":0.}
ARMS=("anchor","first_only","commit")


def digest(raw):
    return sha256(raw).hexdigest()


def raw_rows(path):
    return json.loads(decompress(path.read_bytes()))


def frozen_inputs():
    old=json.loads(SOURCE.read_bytes())
    docs=Path("docs")
    catalog={i["id"]:i for i in json.loads((docs/"bots.json").read_bytes())}
    champ,graph=[(docs/catalog[k]["path"]).read_bytes() for k in (policy.prior.CONTROL,"graph-imitation")]
    pins={k:digest(v) for k,v in dict(champion=champ,graph=graph,job=Path(policy.__file__).read_bytes(),
               simulator=Path("simulator.py").read_bytes()).items()}
    if old["pins"]!=pins or pins["job"]!=JOB_SHA:
        raise ValueError("Frozen package, comparator, or simulator changed")
    prior_board_ids=set()
    for split in ("fit","hold"):
        raw=SOURCE.with_suffix(f".{split}.json.gz").read_bytes()
        if digest(raw)!=old["hashes"][split]:
            raise ValueError("Old corpus has changed")
        prior_board_ids.update(r["seed"] for r in json.loads(decompress(raw)))
    if prior_board_ids.intersection(range(SEED,SEED+BOARDS)):
        raise ValueError("Replication overlaps original fit or holdout")
    return pins,champ,graph


def summary(rows):
    out={}
    for strict in (False,True):
        view=[r for r in rows if r["strict"]==strict]
        d=dict(games=len(view),triggered=sum(r["trigger"] is not None for r in view),
               triggers=dict(Counter(">".join(r["trigger"][3:5]) for r in view if r["trigger"])))
        for j,arm in enumerate(ARMS):
            v=[r["outcomes"][j] for r in view]
            d[arm]=dict(wins=sum(w for w,e,t in v),edited_games=sum(bool(e) for w,e,t in v),
                        edits=sum(e for w,e,t in v),packages=sum(r["counts"][j][0] for r in view),
                        committed_builds=sum(r["counts"][j][1] for r in view))
        out["strict" if strict else "ordinary"]=d
    return out


def intervals(rows):
    out={}
    for j in (0,1):
        for k,n in (("ordinary",4),("strict",4),("pooled",8)):
            groups=defaultdict(int)
            for r in rows:
                if k=="pooled" or r["strict"]==(k=="strict"):
                    groups[r["seed"]]+=r["outcomes"][2][0]-r["outcomes"][j][0]
            x=list(groups.values())
            den=n*len(x)
            rng=Random(406+j)
            boot=sorted(sum(rng.choices(x,k=len(x)))/den for _ in range(8192))
            out[k+"_"+ARMS[j]]=dict(delta=sum(x),gain=sum(x)/den,lower=boot[204],upper=boot[7987])
    return out


def passes(d,ci):
    return (all(v["commit"]["wins"]-v["anchor"]["wins"]>=RULES["min_win_gain"]*v["games"]
                and v["commit"]["wins"]>v["first_only"]["wins"] for v in d.values())
            and ci["pooled_anchor"]["lower"]>RULES["pooled_lower_gt"])


def jobs():
    return [(SEED+i,i%6,p,b) for i in range(BOARDS) for p in range(4) for b in (False,True)]


def validate(rows):
    for r,q in zip(rows,jobs(),strict=True):
        if tuple(r[k] for k in ("seed","order","seat","strict"))!=q:
            raise ValueError("Unbalanced held panel")
        assert r["outcomes"][0][1]==0 and r["counts"][0]==[0,0]
        if r["trigger"] is None:
            assert r["outcomes"].count(r["outcomes"][0])==3
        for counts,record in zip(r["counts"],r["outcomes"],strict=True):
            started,finished=counts
            assert 0<=finished<=started<=5
            win,edits,turn=record
            assert win in (0,1) and 0<=edits<=2*started and turn>0


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    pins,champ,graph=frozen_inputs()
    with ProcessPoolExecutor(a.workers,initializer=policy.prior.base.init,
                             initargs=("docs/runtime",json.loads(champ),graph)) as pool:
        rows=list(pool.map(policy.match,jobs(),chunksize=3))
    validate(rows)
    path=a.output.with_suffix(".games.json.gz")
    hash0=policy.write_raw(path,rows)
    result,ci=summary(rows),intervals(rows)
    report=dict(seed=SEED,boards=BOARDS,games=len(rows)*3,pins=pins,raw_sha256=hash0,
                rules=RULES, results=result,intervals=ci,replicated=passes(result,ci),published=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip())
    save(a.output,report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
