"""Train a pregame board-context selector of complete frozen planning policies."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from board import TOUCHES
from collect_search_teacher import init
from diagnose_dice_variance import dice
from fit_dense_value import CONTROL,PIN
from planning_snake import board_features
from run import Simulation
import train_discard_horizon as core
from train_planning_v2 import paired,save
import validate_strong as standard

IDS=(CONTROL,"planning-winning-offer-55","planning-trade-defense-36","planning-snake-11")
MARGIN=.015
RIDGE=.24


def features(board,seat):
    profiles=board_features(board)
    field=[0]*5
    for r,n in zip(board.resources,board.numbers,strict=True):
        if n:field[r]+=6-abs(7-n)
    edges=[(a,b,k) for a,b,k in board.ports if k is not None]
    # Public measures only; no seed, opponent assignment or future gameplay.
    export=[max(profiles[a][0][k],profiles[b][0][k])/8 for a,b,k in edges]
    pips=[sum(x[0]) for x in profiles]
    diversified=sum(sum(v>0 for v in p)>=3 and sum(p)>=10 for p,_,_ in profiles)
    city=sum(p[3]>0 and p[4]>0 and sum(p)>=9 for p,_,_ in profiles)
    roads=sum(p[0]>0 and p[1]>0 and sum(p)>=9 for p,_,_ in profiles)
    hot_coast=sum(pips[a]+pips[b]>=17 for a,b,_ in board.ports)
    return [*(x/20 for x in field),sum(export)/len(export),
            diversified/12,city/12,roads/12,hot_coast/9,
            sum(1 for tiles,p in zip(TOUCHES,pips,strict=True) if len(tiles)<3 and p>=8)/15,
            max(pips)/15,*(float(i==seat) for i in range(3))]


def play(job):
    seed,offset,seat,strict,cfg=job
    wins=[]; turns=[]
    x=None
    for policy in cfg:
        bots=core.seats_for(policy,seed,seat,standard.ORDERS[offset%6],strict)
        sim=Simulation(seed,bots,resource_observers=True)
        g=sim.game
        g.dice=dice(seed ^ 0x3A10F57D)
        for _ in range(20000):
            if g.winner is not None:
                break
            bot,v=sim.decision()
            sim.advance(bot.choose(v))
        if g.winner is None:
            raise RuntimeError("Incomplete policy game")
        if x is None:x=features(g.board,seat)
        wins.append(int(g.winner==seat));turns.append(g.turn)
    return dict(seed=seed,order=offset%6,seat=seat,strict=strict,x=x,wins=wins,turns=turns)


def fit(rows):
    center=np.mean([r["x"] for r in rows],axis=0)
    scale=np.maximum(.07,np.std([r["x"] for r in rows],axis=0))
    heads=[]
    for strict in (False,True):
        group=[r for r in rows if r["strict"]==strict]
        x=(np.asarray([r["x"] for r in group])-center)/scale
        x=np.column_stack((np.ones(len(x)),x))
        values=np.asarray([r["wins"] for r in group])
        y=values[:,1:]-values[:,0:1]
        penalty=np.diag([0.]+[RIDGE]*(x.shape[1]-1))
        heads.append(np.linalg.solve(x.T@x/len(x)+penalty,x.T@y/len(x)))
    averages=np.mean([r["wins"] for r in rows],axis=0)
    return dict(center=center.tolist(),scale=scale.tolist(),heads=[z.tolist() for z in heads],
                fixed_best=int(np.argmax(averages)),fixed_fit_rates=averages.tolist(),
                ridge=RIDGE,threshold=MARGIN,policy_ids=IDS)


def choice(model,x):
    z=np.r_[1.,(np.asarray(x)-model["center"])/model["scale"]]
    heads=np.asarray([z@np.asarray(h) for h in model["heads"]])
    low=heads.min(axis=0)
    i=int(np.argmax(low))
    return i+1 if low[i]>=model["threshold"] else 0


def audit(rows,model):
    out={}
    for strict in (False,True):
        group=[r for r in rows if r["strict"]==strict]
        ids=[choice(model,r["x"]) for r in group]
        selected=Counter(IDS[i] for i in ids)
        boards={}
        for r,i in zip(group,ids,strict=True):
            b=boards.setdefault(r["seed"],[0]*(len(IDS)+1))
            for j,w in enumerate(r["wins"]):
                b[j]+=w
            b[-1]+=r["wins"][i]
        def boardrow(i):return [[seed,b[i],4,0,0] for seed,b in sorted(boards.items())]
        out["strict" if strict else "ordinary"]=dict(
            games_per_arm=len(group),selected=dict(selected),selected_wins=sum(b[-1] for b in boards.values()),
            fixed_wins={k:sum(b[i] for b in boards.values()) for i,k in enumerate(IDS)},
            vs_anchor=paired(boardrow(-1),boardrow(0)),
            vs_fixed_best=paired(boardrow(-1),boardrow(model["fixed_best"])),
            hindsight_upper_bound=sum(max(r["wins"]) for r in group))
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--seed",type=int,default=31847000)
    p.add_argument("--fit-boards",type=int,default=108)
    p.add_argument("--ordinary",type=int,default=108)
    p.add_argument("--strict",type=int,default=48)
    a=p.parse_args()
    if any(not 0<n<1000 or n%6 for n in (a.fit_boards,a.ordinary,a.strict)):
        p.error("Use complete six-board blocks")
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    files=[(docs/cat[k]["path"]).read_bytes() for k in IDS]
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    hashes=[sha256(b).hexdigest() for b in files]
    if hashes[0]!=PIN:raise ValueError("Wrong incumbent")
    cfg=[json.loads(b) for b in files]
    meta=dict(seed=a.seed,fit_boards=a.fit_boards,ordinary=a.ordinary,strict=a.strict,
              head=check_output(["git","rev-parse","HEAD"],text=True).strip(),
              config_sha256=dict(zip(IDS,hashes,strict=True)),graph_sha256=sha256(graph).hexdigest(),
              source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
              simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest())
    checkpoint=a.output.with_suffix(".partial.json")
    rows={}
    if checkpoint.exists():
        snap=json.loads(checkpoint.read_text())
        if snap["meta"]!=meta:raise ValueError("Wrong checkpoint")
        rows={(r["seed"],r["seat"]):r for r in snap["rows"]}
    def run(pool,jobs,label):
        pending=[j for j in jobs if (j[0],j[2]) not in rows]
        for i,r in enumerate(pool.map(play,pending,chunksize=2),1):
            rows[r["seed"],r["seat"]]=r
            if i%48==0 or i==len(pending):
                save(checkpoint,dict(meta=meta,rows=list(rows.values())))
                print(label,i,"of",len(pending),"paired policy sets",flush=True)
        return [rows[j[0],j[2]] for j in jobs]
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),cfg[0],graph)) as pool:
        dev=run(pool,[(a.seed+1000*strict+i,i,s,strict,cfg) for i in range(a.fit_boards)
                      for strict in (False,True) for s in range(4)],"fit")
        model=fit(dev)
        save(a.output.with_suffix(".model.json"),model)
        hold=run(pool,[(a.seed+2000+1000*strict+i,i,s,strict,cfg)
                       for strict,n in ((False,a.ordinary),(True,a.strict))
                       for i in range(n) for s in range(4)],"held")
    assert not {r["seed"] for r in dev}&{r["seed"] for r in hold}
    z=a.output.with_suffix(".episodes.json.gz")
    with z.open("wb") as raw,gzip.GzipFile(fileobj=raw,mode="wb",filename="",mtime=0) as f:
        f.write(json.dumps({"fit":dev,"hold":hold},separators=(",",":")).encode())
    outcome=audit(hold,model)
    save(a.output,dict(meta=meta,fit_games=len(dev)*len(IDS),held_games=len(hold)*len(IDS),
                       outcome=outcome,model_sha256=sha256(a.output.with_suffix(".model.json").read_bytes()).hexdigest(),
                       raw_sha256=sha256(z.read_bytes()).hexdigest()))
    checkpoint.unlink(missing_ok=True)
    print(json.dumps(outcome,indent=2))


if __name__=="__main__":
    main()
