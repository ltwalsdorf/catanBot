"""Learn which legal economic move differences persist through the next own roll."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

import collect_public_afterstate_menus as menus
from collect_future_world_teacher import sampled_future
from collect_search_teacher import init
from diagnose_dice_variance import dice
from fit_dense_value import CONTROL,PIN
from planning_certified_finish import initial
from simulator import Action
from train_coverage_first_rank import write_raw
from train_planning_v2 import save
from train_shared_afterstate_rank import vector

TAPES=4
BUDGET={"fit":5,"hold":4}
BUILD=(*menus.BUILD,"bank")
FAMILY_NAMES=menus.FAMILIES
FLOORS={"fit":4,"hold":3}


def snapshot(g,seat,offset):
    v=g.view(seat=seat)
    b,r=v.buildings,v.roads
    map_items=([list(x) for x in enumerate(b) if x[1] and x[1][0]==seat],
               [i for i,x in enumerate(r) if x==seat])
    flags=menus.state(v,initial(v))[-4:]
    counts=Counter()
    for e in g.events[offset:]:
        if e.data and e.data[0]==seat:
            if e.kind=="build" and sum(e.data[3]):
                counts[e.data[1]]+=1
            elif e.kind in ("buy","bank_trade"):
                counts["bank" if e.kind=="bank_trade" else "buy"]+=1
    return {"turn":g.turn,"sites":menus.stable(map_items),"hand":list(v.hand),
            "development":menus.stable(sorted((kind,t<v.turn) for kind,t in v.development)),
            "funded":list(flags),"paid":[counts[k] for k in BUILD],"score":v.scores[seat]}


def short_branch(sim,memo,action,key,seat):
    s=deepcopy(sim,dict(memo))
    g=s.game
    g.dice=dice(key ^ 0x320CC315)
    sampled_future(g,key ^ 0x320D3C4)
    begin=g.turn
    offset=len(g.events)
    exit_turn=None
    s.advance(action)
    for _ in range(6000):
        if g.winner is not None:
            return [exit_turn,None,int(g.winner==seat)]
        if exit_turn is None and g.turn>begin:
            exit_turn=snapshot(g,seat,offset)
        if g.turn>begin and g.active==seat and g.actor==seat and g.phase=="main" and g.offer is None:
            return [exit_turn,snapshot(g,seat,offset),None]
        bot,v=s.decision()
        s.advance(bot.choose(v))
    raise ValueError("Short comparison did not reach a checkpoint")


def budget(census):
    counts,plans=menus.schedule(census)
    chosen={}
    for f,rows in plans.items():
        cell=Counter()
        chosen[f]=[]
        for r in rows:
            k=(r["strict"],r["slot"])
            if cell[k]<BUDGET[f]:
                chosen[f].append(r)
                cell[k]+=1
        if len(cell)<12 or any(n<FLOORS[f] for n in cell.values()):
            raise ValueError("Insufficient balanced sample for the predeclared checkpoint test")
    return counts,chosen


def label(r):
    sim,p=menus.replay(r)
    moves=[Action(a,tuple(z)) for a,z in [v["move"] for v in p["actions"]]]
    for a in moves:
        sim.game.validate(a)
    memo={id(m):m for bot in sim.bots if (m:=getattr(getattr(bot,"bot",bot),"model",None)) is not None}
    ti=((r["seed"]*4+r["seat"])*20000+r["step"])*16
    keys=list(range(ti,ti+TAPES))
    return {**r,"position":p,"tapes":keys,
            "branches":[[short_branch(sim,memo,a,k,r["seat"]) for a in moves] for k in keys]}


def material(a,b):
    return a["sites"]!=b["sites"] or a["funded"]!=b["funded"] or a["score"]!=b["score"]


def snapshots_equal(a,b):
    return all(a[k]==b[k] for k in ("sites","hand","development","funded","score"))


def comparisons(rows):
    for r in rows:
        a,*alt=r["position"]["actions"]
        for j,b in enumerate(alt,1):
            pairs=[[t[0],t[j]] for t in r["branches"]]
            yield r,a,b,pairs


def predictors(a,b,context):
    # Explicit source and destination flags distinguish action pairs (direction matters).
    x=[int(menus.family(v["move"][0])==k) for v in (a,b) for k in FAMILY_NAMES]
    if context:
        x.extend(vector(b,a,True))
    return x


def model(rows,context):
    x,y=[],[]
    for r,a,b,pairs in comparisons(rows):
        for left,right in pairs:
            if left[1] is not None and right[1] is not None:
                x.append(predictors(a,b,context))
                y.append(int(material(left[1],right[1])))
    x,y=np.array(x),np.array(y)
    scale=np.maximum(.1,np.sqrt((x*x).mean(axis=0)))
    z=np.c_[np.ones(len(x)),x/scale]
    penalty=.25*np.eye(z.shape[1])
    penalty[0,0]=0
    w=np.linalg.solve(z.T@z/len(z)+penalty,z.T@y/len(z))
    return {"context":context,"scale":scale.tolist(),"weights":w.tolist(),"constant":float(y.mean()),"examples":len(y)}


def predict(m,a,b):
    return float(np.clip(np.r_[1,np.array(predictors(a,b,m["context"]))/m["scale"]]@m["weights"],0,1))


def summary(rows,models):
    groups={}
    for strict in (False,True):
        info=Counter()
        by={}
        loss={k:0. for k in ("constant","family","context")}
        quotes={k:0. for k in loss}
        for r,a,b,pairs in comparisons(rows):
            if r["strict"]!=strict:
                continue
            d=f'{a["move"][0]}>{b["move"][0]}'
            counts=by.setdefault(d,Counter())
            for left,right in pairs:
                for t in (info,counts):
                    t["paired"]+=1
                    if left[0] is not None and right[0] is not None:
                        t["exit_comparable"]+=1
                        t["exit_material"]+=material(left[0],right[0])
                        t["exit_same_focal_economy"]+=snapshots_equal(left[0],right[0])
                        t["exit_same_paid_counts"]+=left[0]["paid"]==right[0]["paid"]
                    if left[1] is not None and right[1] is not None:
                        t["next_comparable"]+=1
                        t["next_material"]+=material(left[1],right[1])
                        t["next_different_sites"]+=left[1]["sites"]!=right[1]["sites"]
                        t["next_same_focal_economy"]+=snapshots_equal(left[1],right[1])
                    else:
                        t["censored_by_terminal"]+=1
                if left[1] is not None and right[1] is not None:
                    y=float(material(left[1],right[1]))
                    pred={"constant":models["family"]["constant"],
                          **{k:predict(m,a,b) for k,m in models.items()}}
                    for k,p in pred.items():
                        quotes[k]+=p
                        loss[k]+=(p-y)**2
        groups["strict" if strict else "ordinary"]={
            "counts":dict(info),"directions":{k:dict(v) for k,v in by.items()},
            "brier":{k:v/info["next_comparable"] for k,v in loss.items()},
            "mean_forecast":{k:v/info["next_comparable"] for k,v in quotes.items()}}
    return groups


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seed",type=int,default=33947000)
    p.add_argument("--boards",type=int,default=24)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<1000 or a.boards%6:
        p.error("Use complete balanced opponent-order panels")
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    champion=(docs/cat[CONTROL]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champion).hexdigest()!=PIN:
        raise ValueError("Wrong incumbent")
    meta={"seed":a.seed,"boards":a.boards,"tapes":TAPES,"budget":BUDGET,"champion":CONTROL,
          "champion_sha256":PIN,"graph_sha256":sha256(graph).hexdigest(),
          "simulator_sha256":sha256(Path("simulator.py").read_bytes()).hexdigest(),
          "source_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
          "base":check_output(["git","rev-parse","HEAD"],text=True).strip()}
    census={}
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champion),graph)) as pool:
        for f,shift in (("fit",0),("hold",2000)):
            jobs=[(a.seed+shift+i,i%6,s,t) for i in range(a.boards) for t in (False,True) for s in range(4)]
            census[f]=[]
            for i,r in enumerate(pool.map(menus.census_job,jobs),1):
                census[f].append(r)
                if i%48==0:
                    print("census",f,i,"of",len(jobs),flush=True)
        counts,plans=budget(census)
        digests={"census":write_raw(a.output.with_suffix(".census.json.gz"),census)}
        data={}
        for f in ("fit","hold"):
            data[f]=[]
            for i,r in enumerate(pool.map(label,plans[f]),1):
                data[f].append(r)
                if i%8==0:
                    print("checkpoints",f,i,"of",len(plans[f]),flush=True)
            digests[f]=write_raw(a.output.with_suffix(f".{f}.json.gz"),data[f])
            if f=="fit":
                models={k:model(data[f],ctx) for k,ctx in (("family",False),("context",True))}
                mp=a.output.with_suffix(".model.json")
                save(mp,models)
    save(a.output,dict(meta=meta,counts=counts,digests=digests,model_sha256=sha256(mp.read_bytes()).hexdigest(),
                       summaries={k:summary(rows,models) for k,rows in data.items()},terminal_win_labels=False))
    print("done",flush=True)


if __name__=="__main__":
    main()
