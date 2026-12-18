"""Fit all first-road alternatives to paired wins and early paid port acquisition."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from board import road_expansion_sites
from collect_public_afterstate_menus import stable
from collect_search_teacher import init
from fit_dense_value import CONTROL,PIN
from planning_first_port_road import first_road,options
from planning_snake import board_features
from simulator import Action
from train_coverage_first_rank import source,write_raw
from train_distinct_turn_plans import memory
from train_expert_disagreement import dice, sampled_future, locked
from train_planning_v2 import save

TAPES=3
TURN_LIMIT=24
RIDGE=.4
MARGIN=.035
FEATURES=("incumbent_score","quality_port","near_port_count","two_road_port_count",
          "near_frontier","best_near_pips","best_near_diversity","matched_port_supply",
          "near_port_site_pips")


def geometry(v,a):
    prof=board_features(v.board)
    existing=next(i for i,b in enumerate(v.buildings) if b==(v.seat,1))
    current,_,ports=prof[existing]
    near=[]
    target=[]
    for s,d in road_expansion_sites(v.buildings,v.roads,v.seat,a.args[0]):
        pp,_,ks=prof[s]
        if d==1:
            near.append(pp)
        if 1<=d<=2:
            target.extend((s,d,k) for k in ks if k not in ports)
    # All port candidates, not solely the nearest direction from a weighted bot.
    return ([options(v,a.args[0],True)[0],sum(d==1 for _,d,_ in target),
             sum(d==2 for _,d,_ in target),len(near),max((sum(p) for p in near),default=0),
             max((sum(x==0 and y>0 for x,y in zip(current,p)) for p in near),default=0),
             max((sum(current)/5 if k is None else current[k] for _,_,k in target),default=0),
             max((sum(prof[s][0]) for s,d,_ in target if d==1),default=0)],
            sorted({s for s,_,_ in target}))


def opening(job):
    sim=source(*job)
    for _ in range(24):
        b,v=sim.decision()
        guard=locked(b)
        a=b.choose(v)
        if v.seat==job[2] and v.phase=="setup_road":
            if not first_road(v) or guard or locked(b):
                raise ValueError("Unexpected first-road state")
            rows=[]
            for m in (a,*sorted((x for x in v.actions if x!=a),key=lambda x:x.args)):
                sim.game.validate(m)
                f,targets=geometry(v,m)
                rows.append(dict(edge=m.args[0],x=[b.score(v,m),*f],targets=targets))
            return sim,rows
        sim.advance(a)
    raise RuntimeError("First road missing")


def branch(sim,memo,edge,key,seat,targets):
    s=deepcopy(sim,dict(memo))
    s.game.dice=dice(key ^ 0x83157AF91)
    sampled_future(s.game,key ^ 0x6B2A8801F)
    s.advance(Action("road",(edge,)))
    founded=None
    for _ in range(20000):
        if s.game.winner is not None:
            return [int(s.game.winner==seat),founded,s.game.turn]
        b,v=s.decision()
        a=b.choose(v)
        if (founded is None and v.turn<=TURN_LIMIT and v.seat==seat
            and v.phase=="main" and a.kind=="settlement" and a.args[0] in targets):
            founded=v.turn
        s.advance(a)
    raise RuntimeError("Unfinished rollout")


def selects(rows,models):
    x=np.array([r["x"] for r in rows])
    x=x[1:]-x[0]
    out={}
    for k,m in models.items():
        g=(x/np.array(m["scale"]))@np.array(m["weights"])
        j=int(np.argmax(g))
        out[k]=j+1 if g[j]>=MARGIN else 0
    return out


def roll(task):
    job,models=task
    seed,order,seat,strict=job
    sim,rows=opening(job)
    picks=selects(rows,models) if models else {}
    ids=sorted({0,*picks.values()}) if models else list(range(len(rows)))
    keys=[int(stable("opening-road-outcome-v1",seed,seat,strict,i)[:15],16) for i in range(TAPES)]
    memo=memory(sim)
    return dict(seed=seed,order=order,seat=seat,strict=strict,actions=rows,picks=picks,ids=ids,keys=keys,
        y=[[branch(sim,memo,rows[j]["edge"],k,seat,rows[j]["targets"]) for j in ids] for k in keys])


def fit(rows,port_fraction):
    x,y,w=[],[],[]
    for r in rows:
        anchor,*alts=r["actions"]
        p=np.array([[z[0]*(1-port_fraction)+port_fraction*(z[1] is not None)
                     for z in tape] for tape in r["y"]])
        for j,b in enumerate(alts,1):
            x.append(np.array(b["x"])-anchor["x"])
            y.append(float((p[:,j]-p[:,0]).mean()))
            w.append(1/len(alts))
    x,y,w=map(np.asarray,(x,y,w))
    scale=np.maximum(.1,np.sqrt(np.average(x*x,axis=0,weights=w)))
    z=x/scale
    a=(z*w[:,None]).T@z/w.sum()+RIDGE*np.eye(z.shape[1])
    weights=np.linalg.solve(a,z.T@(w*y)/w.sum())
    return dict(port_fraction=port_fraction,scale=scale.tolist(),weights=weights.tolist())


def report(rows,models):
    out={}
    for strict in (False,True):
        metrics={k:dict(terminal=0,early_paid_port=0,edits=0,port_routes=0)
                 for k in ("incumbent",*models)}
        subset=[r for r in rows if r["strict"]==strict]
        halves={k:[0,0] for k in metrics}
        for r in subset:
            for k,j in dict(incumbent=0,**r["picks"]).items():
                idx=r["ids"].index(j)
                vals=[y[idx] for y in r["y"]]
                wins=sum(x[0] for x in vals)
                m=metrics[k]
                m["terminal"]+=wins
                m["early_paid_port"]+=sum(x[1] is not None for x in vals)
                m["edits"]+=bool(j)
                m["port_routes"]+=bool(r["actions"][j]["targets"])
                halves[k][(r["seed"]//6)%2]+=wins
        out[str(strict).lower()]=dict(n=len(subset)*TAPES,metrics=metrics,board_halves=halves)
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=34947000)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    docs=Path("docs")
    cat={x["id"]:x for x in json.loads((docs/"bots.json").read_text())}
    champ=(docs/cat[CONTROL]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=PIN:
        raise ValueError("Wrong incumbent")
    plan={k:[(a.seed+d+i,i%6,s,t) for i in range(n) for s in range(4) for t in (False,True)]
          for k,d,n in (("fit",0,18),("hold",2000,12))}
    hashes={}
    model={}
    data={}
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for k,jobs in plan.items():
            data[k]=[]
            for i,row in enumerate(pool.map(roll,[(x,model) for x in jobs]),1):
                data[k].append(row)
                if i%24==0:
                    print(k,i,len(jobs),flush=True)
            hashes[k]=write_raw(a.output.with_suffix(f".{k}.json.gz"),data[k])
            if k=="fit":
                model={n:fit(data[k],f) for n,f in (("terminal",0.),("joint",.25))}
                out=a.output.with_suffix(".model.json")
                save(out,model)
                hashes["model"]=sha256(out.read_bytes()).hexdigest()
                print("model frozen", hashes["model"],flush=True)
    held=report(data["hold"],model)
    meta=dict(seed=a.seed,champion=PIN,graph=sha256(graph).hexdigest(),base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
              simulator=sha256(Path("simulator.py").read_bytes()).hexdigest(),source=sha256(Path(__file__).read_bytes()).hexdigest(),
              features=FEATURES,margin=MARGIN,ridge=RIDGE,early_game_turn_limit=TURN_LIMIT,tapes=TAPES,
              plan_sha256=stable(plan))
    total=sum(len(t) for r in data.values() for x in r for t in x["y"])
    save(a.output,dict(meta=meta,hashes=hashes,held=held,branches=total,source_games={k:len(x) for k,x in plan.items()},
                       diagnostic_pass=all(g["metrics"]["joint"]["edits"]>=8 and
                        g["metrics"]["joint"]["terminal"]>max(g["metrics"][k]["terminal"] for k in ("terminal","incumbent"))
                        for g in held.values())))
    print(json.dumps(held),flush=True)


if __name__=="__main__":
    main()
