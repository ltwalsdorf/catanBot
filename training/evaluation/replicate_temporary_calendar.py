"""Independent replication of Ch411's exact four-turn calendar strategy."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from subprocess import check_output

import train_temporary_pressure_router as frozen
from train_planning_v2 import save

SEED=43147000
BOARDS=144
SOURCE=Path("experiments/challengers/411/paired.json")
SOURCE_PIN="f03d8c2ad239d0a42f16c0d5518b4dc6d317b50f42eb33c656f263d79deabc20"
JOB_PIN="8d64e9235b4086d7b5552955fe66f39aad3d822942ceeb62b25fa1a629159af5"
MIN_GAIN=.015
KEYS=("seed","order","seat","strict")
ARMS=("anchor","calendar")


def frozen_inputs():
    data=SOURCE.read_bytes()
    if sha256(data).hexdigest()!=SOURCE_PIN:
        raise ValueError("Source report altered")
    prev=json.loads(data)
    d=Path("docs")
    cat={x["id"]:x for x in json.loads((d/"bots.json").read_bytes())}
    anchor,graph,old=[(d/cat[k]["path"]).read_bytes() for k in
                      (frozen.prior.CONTROL,"graph-imitation",frozen.PREDECESSOR)]
    pins={k:sha256(b).hexdigest() for k,b in dict(champion=anchor,graph=graph,predecessor=old,
         simulator=Path("simulator.py").read_bytes(),job=Path(frozen.__file__).read_bytes()).items()}
    if pins!=prev["pins"] or pins["job"]!=JOB_PIN or prev["arms"][:2]!=list(ARMS):
        raise ValueError("Frozen source or opponent pins changed")
    old_boards=set()
    for fold in ("fit","hold"):
        z=SOURCE.with_suffix(f".{fold}.json.gz").read_bytes()
        if sha256(z).hexdigest()!=prev["hashes"][fold]:
            raise ValueError("Source archive changed")
        old_boards.update(r["seed"] for r in json.loads(decompress(z)))
    if old_boards.intersection(range(SEED,SEED+BOARDS)):
        raise ValueError("Original and replication boards overlap")
    return pins,(str(d/"runtime"),json.loads(anchor),graph,json.loads(old))


def jobs():
    return [(SEED+i,i%6,s,b) for i in range(BOARDS) for s in range(4) for b in (False,True)]


def match(keys):
    row=dict(zip(KEYS,keys,strict=True))
    a,b=[frozen.play(row,k) for k in (0,1)]
    if (a["x"],a["trigger"])!=(b["x"],b["trigger"]):
        raise ValueError("Matched traces diverged before their scheduled switch")
    return {**row,"trigger":a["trigger"],"outcomes":[[q["win"],q["edits"],q["turn"]] for q in (a,b)],
            "stats":[q["stats"] for q in (a,b)],"traces":[q["trace"] for q in (a,b)]}


def validate(rows):
    for keys,r in zip(jobs(),rows,strict=True):
        if tuple(r[k] for k in KEYS)!=keys:
            raise ValueError("Unequal board, order, or seat schedule")
        a,b=r["outcomes"]
        assert a[1]==0
        for j,z in enumerate((a,b)):
            wins,borrowed,turn=z
            windows,pressure,used,restores=r["stats"][j]
            assert wins in (0,1) and turn>0 and borrowed==used
            assert 0<=restores<=used<=frozen.BUDGET and 0<=pressure<=windows<=frozen.WINDOW
        if r["traces"][0]==r["traces"][1] or b[1]==0:
            assert r["traces"][0]==r["traces"][1] and (a[0],a[2])==(b[0],b[2])
        if r["trigger"] is None:
            assert a==b


def interval(deltas,per_board):
    n=len(deltas)
    if not n:
        raise ValueError("No paired boards")
    rng=Random(412)
    trials=sorted(sum(rng.choices(deltas,k=n))/(n*per_board) for _ in range(8192))
    return dict(gain=sum(deltas)/(n*per_board),lower=trials[204],upper=trials[7987])


def metrics(rows):
    out={}
    for name,b,n in (("ordinary",False,4),("conservative",True,4),("pooled",None,8)):
        d=Counter()
        board=defaultdict(int)
        dose=Counter()
        for r in rows:
            if b is not None and r["strict"]!=b:
                continue
            a,v=r["outcomes"]
            d.update(games=1,anchor=a[0],calendar=v[0],calendar_only=int(v[0]>a[0]),
                     anchor_only=int(a[0]>v[0]),changed_games=int(r["traces"][0]!=r["traces"][1]),
                     triggered=int(r["trigger"] is not None))
            board[r["seed"]]+=v[0]-a[0]
            dose[v[1]]+=1
        split=[sum(v for k,v in board.items() if (k-SEED)//6%2==j) for j in (0,1)]
        out[name]=dict(d,interval=interval([board[k] for k in sorted(board)],n),
                       balanced_block_net_wins=split,borrowed_turns=dict(dose))
    return out


def qualifies(records):
    return (all(records[k]["interval"]["gain"]>=MIN_GAIN and min(records[k]["balanced_block_net_wins"])>=0
                for k in ("ordinary","conservative"))
            and records["pooled"]["interval"]["lower"]>0)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    pins,args=frozen_inputs()
    with ProcessPoolExecutor(a.workers,initializer=frozen.initialize,initargs=args) as pool:
        rows=list(pool.map(match,jobs(),chunksize=3))
    validate(rows)
    raw=frozen.write_raw(a.output.with_suffix(".games.json.gz"),rows)
    r=metrics(rows)
    report=dict(seed=SEED,boards=BOARDS,arms=ARMS,games=2*len(rows),pins=pins,source_report=SOURCE_PIN,
                raw_sha256=raw,base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                min_gain=MIN_GAIN,metrics=r,replicated=qualifies(r),published=False)
    save(a.output,report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
