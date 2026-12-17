"""Learn a one-time early-game switch from matched public economic states."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from board import TOUCHES
from collect_future_world_teacher import sampled_future
from collect_search_teacher import init
from diagnose_dice_variance import dice
from fit_dense_value import CONTROL,PIN
from planning_snake import board_features
from run import Simulation
from planning_v2 import production
from simulator import bank_rate
import train_discard_horizon as core
from train_planning_v2 import paired,save
import validate_strong as standard

IDS=(CONTROL,"planning-winning-offer-55")
WORLDS=4
MARGIN=.015
RIDGE=.24


def features(v):
    mine=v.seat
    eco=production(v.board,v.buildings,v.robber)
    my=eco[mine]
    return [*my,
            sum(my),sum(p>0 for p in my)/5,min(my[0],my[1]),min(my[3]/2,my[4]/3),
            min(my[2:]),max(sum(p) for i,p in enumerate(eco) if i!=mine),
            v.scores[mine]/10,max(s for i,s in enumerate(v.scores) if i!=mine)/10,
            *(x/5 for x in v.hand),sum(v.hand)/10,
            *(bank_rate(v.board.ports,v.buildings,mine,i)/4 for i in range(5)),
            *(float(i==mine) for i in range(3))]


def compatible(left,right):
    return all(left.get(k)==right.get(k) for k in left.keys()|right.keys()
               if k not in ("parameters","experiment"))


def switch(bot,source):
    # Both released models have the same class and all other settings.
    # Preserve every observation, RNG state, trade flag and prior decision.
    if getattr(bot,"cert_queue",()) or not hasattr(bot,"policy"):
        raise ValueError("Bad policy-switch boundary")
    bot.policy=source.policy
    bot.weights=source.weights


def play(job):
    seed,offset,seat,strict,cfg=job
    bots=core.seats_for(cfg[0],seed,seat,standard.ORDERS[offset%6],strict)
    sim=Simulation(seed,bots,resource_observers=True)
    sim.game.dice=dice(seed ^ 0xCF19763F)
    for _ in range(20000):
        if sim.game.winner is not None:
            raise RuntimeError("Game finished before intended early boundary")
        bot,v=sim.decision()
        if (v.turn>=12 and v.seat==seat and v.phase=="roll" and v.offer is None and
                not getattr(bot,"cert_queue",())):
            break
        sim.advance(bot.choose(v))
    else:
        raise RuntimeError("Did not reach intended boundary")
    x=features(v)
    memo={id(sim.game.dice):sim.game.dice}  # Replaced before each branch steps.
    for b in bots:
        model=getattr(getattr(b,"bot",b),"model",None)
        if model is not None:
            memo[id(model)]=model
    replacement=core.policy(0,seat,cfg[1])
    wins=[]; turns=[]
    for k in range(WORLDS):
        w=[]; t=[]
        for arm in range(2):
            twin=deepcopy(sim,dict(memo))
            g=twin.game
            key=(seed*4+seat)*32+k
            g.dice=dice(key ^ 0xA0F39B25)
            sampled_future(g,key ^ 0xB7C35D11)
            if arm:
                switch(twin.bots[seat],replacement)
            for _ in range(20000):
                if g.winner is not None:
                    break
                bot,obs=twin.decision()
                twin.advance(bot.choose(obs))
            if g.winner is None:
                raise RuntimeError("Incomplete continuation")
            w.append(int(g.winner==seat)); t.append(g.turn)
        wins.append(w); turns.append(t)
    return dict(seed=seed,order=offset%6,seat=seat,strict=strict,x=x,wins=wins,turns=turns,
                switch_turn=v.turn)


def fit(rows):
    center=np.mean([r["x"] for r in rows],axis=0)
    scale=np.maximum(.07,np.std([r["x"] for r in rows],axis=0))
    heads=[]
    for strict in (False,True):
        group=[r for r in rows if r["strict"]==strict]
        x=(np.asarray([r["x"] for r in group])-center)/scale
        x=np.column_stack((np.ones(len(x)),x))
        values=np.mean([r["wins"] for r in group],axis=1)
        y=values[:,1:]-values[:,0:1]
        penalty=np.diag([0.]+[RIDGE]*(x.shape[1]-1))
        heads.append(np.linalg.solve(x.T@x/len(x)+penalty,x.T@y/len(x)))
    averages=np.mean([r["wins"] for r in rows],axis=(0,1))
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
    report={}
    for strict in (False,True):
        group=[r for r in rows if r["strict"]==strict]
        boards={}
        for r in group:
            boards.setdefault(r["seed"],[]).append(r)
        if any(sorted(r["seat"] for r in b)!=list(range(4)) for b in boards.values()):
            raise ValueError("Incomplete seat balance")
        pair_records=[]
        chosen_boards=[]
        selector_counts=Counter()
        halves=[]
        for lo,hi in ((0,2),(2,4)):
            f=[0,0]
            sc=0
            for r in group:
                i=choice(model,r["x"])
                sc+=sum(w[i] for w in r["wins"][lo:hi])
                for j in range(2):f[j]+=sum(w[j] for w in r["wins"][lo:hi])
            halves.append(dict(fixed_wins=f,selector_wins=sc,vs_incumbent=sc-f[0],
                               vs_fixed_best=sc-f[model["fixed_best"]],games_per_arm=len(group)*2))
        for b in boards.values():
            d=[sum(w[1]-w[0] for r in b for w in r["wins"][l:h]) for l,h in ((0,2),(2,4))]
            pair_records.append(d)
            for r in b:selector_counts[IDS[choice(model,r["x"])]]+=1
            if d[0]>0:
                chosen_boards.append(d)
        a,b=np.asarray(pair_records).T
        corr=float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None
        report["strict" if strict else "ordinary"]=dict(
            boards=len(boards),selector_games_per_arm=len(group)*WORLDS,selected_contexts=dict(selector_counts),
            frozen_model_halves=halves,across_board_replication_correlation=corr,
            first_half_switch_boards=len(chosen_boards),
            second_half_net_wins_on_first_half_selected=sum(d[1] for d in chosen_boards),
            first_half_net_wins_on_selected=sum(d[0] for d in chosen_boards),
            total_net_wins_by_half=[int(a.sum()),int(b.sum())],
            nonzero_both_halves=sum(1 for x,y in pair_records if x and y),
            same_sign_nonzero_boards=sum(1 for x,y in pair_records if x*y>0))
    return report


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--seed",type=int,default=32047000)
    p.add_argument("--fit-boards",type=int,default=48)
    p.add_argument("--ordinary",type=int,default=24)
    p.add_argument("--strict",type=int,default=24)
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
    if not compatible(*cfg): raise ValueError("Non-equivalent architectures")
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
        rows={(r["seed"],r["seat"],r["strict"]):r for r in snap["rows"]}
    def run(pool,jobs,label):
        pending=[j for j in jobs if (j[0],j[2],j[3]) not in rows]
        for i,r in enumerate(pool.map(play,pending,chunksize=2),1):
            rows[r["seed"],r["seat"],r["strict"]]=r
            if i%48==0 or i==len(pending):
                save(checkpoint,dict(meta=meta,rows=list(rows.values())))
                print(label,i,"of",len(pending),"paired policy sets",flush=True)
        return [rows[j[0],j[2],j[3]] for j in jobs]
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),cfg[0],graph)) as pool:
        dev=run(pool,[(a.seed+i,i,s,strict,cfg) for i in range(a.fit_boards)
                      for strict in (False,True) for s in range(4)],"fit")
        model=fit(dev)
        save(a.output.with_suffix(".model.json"),model)
        hold=run(pool,[(a.seed+2000+i,i,s,strict,cfg)
                       for strict,n in ((False,a.ordinary),(True,a.strict))
                       for i in range(n) for s in range(4)],"held")
    assert not {r["seed"] for r in dev}&{r["seed"] for r in hold}
    z=a.output.with_suffix(".episodes.json.gz")
    with z.open("wb") as raw,gzip.GzipFile(fileobj=raw,mode="wb",filename="",mtime=0) as f:
        f.write(json.dumps({"fit":dev,"hold":hold},separators=(",",":")).encode())
    outcome=audit(hold,model)
    save(a.output,dict(meta=meta,fit_games=len(dev)*len(IDS)*WORLDS,held_games=len(hold)*len(IDS)*WORLDS,
                       outcome=outcome,model_sha256=sha256(a.output.with_suffix(".model.json").read_bytes()).hexdigest(),
                       raw_sha256=sha256(z.read_bytes()).hexdigest()))
    checkpoint.unlink(missing_ok=True)
    print(json.dumps(outcome,indent=2))


if __name__=="__main__":
    main()
