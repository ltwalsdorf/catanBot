"""Test frozen port survival forecasts across genuinely played first-road alternatives."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from subprocess import check_output

import numpy as np
from simulator import Action
from train_planning_v2 import ci, save
import fit_opening_route_survival as prior

SEED=39547000
BOARDS=144
MODEL_SHA="7286b363e4a8aa2a64e7b24da682d7201dba35d5a70edb475ee71d2bcb6ffc35"
MIN_DELTA=.15


def compatible(a,b,nonport_a,nonport_b):
    return (a["site"]!=b["site"] and a["d"]==b["d"] and abs(a["pips"]-b["pips"])<=2
            and a["generic"]==b["generic"] and abs(a["supply"]-b["supply"])<=2
            and nonport_b>=nonport_a-1)


def select(arms,model):
    proposals=[]
    for a in arms[0]["targets"]:
        for arm in arms[1:]:
            for b in arm["targets"]:
                if compatible(a,b,arms[0]["nonport"],arm["nonport"]):
                    d=a["prob"][model]-b["prob"][model]
                    proposals.append((d,arm["edge"],a["site"],b["site"]))
    best=max(proposals,default=None)
    return None if best is None or best[0]<=MIN_DELTA else list(best)


def actual(s,edge,j,v):
    sim=deepcopy(s,prior.B.memory(s))
    m=Action("road",(edge,))
    sim.game.validate(m)
    sim.advance(m)
    for _ in range(18):
        bot,w=sim.decision()
        if w.seat==j and w.phase=="setup_settlement":
            return prior.short(w.buildings,v.roads,j,edge),w.buildings
        sim.advance(bot.choose(w))
    raise ValueError("Missing second settlement")


def observe(task):
    seed,order,j,model=task
    sim,choices=prior.B.opening((seed,order,j,False))
    v=sim.game.view()
    own=next(i for i,b in enumerate(v.buildings) if b==(j,1))
    profile=prior.board_features(v.board)
    have=set(profile[own][2])
    rivals=[i for i,b in enumerate(v.buildings) if b and b[0]!=j]
    geom=prior.source.shadows(v)
    arms=[]
    for r in choices:
        edge=r["edge"]
        current=prior.short(v.buildings,v.roads,j,edge)
        shadow=[prior.short(b,v.roads,j,edge) for b in geom]
        realized,before_second=actual(sim,edge,j,v)
        options=[]
        nonport=0
        for q,d in sorted(current.items()):
            ports=set(profile[q][2])-have
            if not ports:
                nonport+=1
                continue
            pips=sum(profile[q][0])
            feature=[1,(3-j)/3,d/2,pips/15,1,
                     min((prior.DIST[q][i] for i in rivals),default=6)/6,
                     mean(int(q not in x) for x in shadow)]
            prob={k:float(prior.sigmoid(np.dot(feature[:len(w)],w))) for k,w in model.items()}
            opts=dict(site=q,d=d,pips=pips,generic=None in ports,
                      supply=max((sum(profile[own][0])/5 if k is None else profile[own][0][k] for k in ports)),
                      prob=prob,blocked=int(q not in realized))
            options.append(opts)
        arms.append(dict(edge=edge, nonport=nonport,targets=options,
                         rivals=sorted(i for i,b in enumerate(before_second) if b and b[0]!=j and v.buildings[i] is None)))
    return dict(seed=seed,order=order,seat=j,arms=arms, picks={
        k:select(arms,k) if j!=3 else None for k in ("proximity","shadow")})


def summary(rows):
    answer={}
    for population,allowed in (("incumbent",lambda i:i==0),("alternatives",lambda i:i!=0)):
        e=defaultdict(list)
        n=losses=0
        for r in rows:
            if r["seat"]==3:
                continue
            for i,arm in enumerate(r["arms"]):
                if not allowed(i):
                    continue
                for q in arm["targets"]:
                    y=q["blocked"]
                    e[r["seed"]].append([(p-y)**2 for p in (q["prob"]["proximity"],q["prob"]["shadow"])])
                    n+=1; losses+=y
        answer[population]=dict(targets=n,losses=losses,
            brier=[mean(z[i] for arr in e.values() for z in arr) for i in range(2)],
            shadow_brier_gain_ci95=ci([mean(p-s for p,s in arr) for arr in e.values()]))
    for k in ("proximity","shadow"):
        picks=[r for r in rows if r["picks"][k] is not None]
        losses=[0,0]
        for r in picks:
            _,edge,a,b=r["picks"][k]
            losses[0]+=next(z["blocked"] for z in r["arms"][0]["targets"] if z["site"]==a)
            losses[1]+=next(z["blocked"] for arm in r["arms"] if arm["edge"]==edge for z in arm["targets"] if z["site"]==b)
        answer[k]=dict(picks=len(picks),boards=len({r["seed"] for r in picks}),losses=losses)
    answer["disagreements"]=sum((r["picks"]["proximity"] or [0,r["arms"][0]["edge"]])[1] !=
                                 (r["picks"]["shadow"] or [0,r["arms"][0]["edge"]])[1] for r in rows)
    answer["rollout_gate"]=answer["shadow"]["boards"]>=24 and answer["disagreements"]>=12
    return answer


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    d=Path("docs")
    cat={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    champ,graph=[(d/cat[k]["path"]).read_bytes() for k in (prior.B.CONTROL,"graph-imitation")]
    blob=Path("experiments/challengers/375/paired.model.json").read_bytes()
    if sha256(champ).hexdigest()!=prior.B.PIN or sha256(blob).hexdigest()!=MODEL_SHA:
        raise ValueError("Pinned source mismatch")
    model=json.loads(blob)
    with ProcessPoolExecutor(a.workers,initializer=prior.B.init,
        initargs=(str(d/"runtime"),json.loads(champ),graph)) as pool:
        rows=list(pool.map(observe,((SEED+i,i%6,s,model) for i in range(BOARDS) for s in range(4)),chunksize=4))
    digest=prior.B.write_raw(a.output.with_suffix(".routes.json.gz"),rows)
    out=summary(rows)
    save(a.output,dict(seed=SEED,boards=BOARDS,model_sha256=MODEL_SHA,data_sha256=digest,summary=out,
                       base=check_output(["git","rev-parse","HEAD"],text=True).strip()))
    print(out,flush=True)


if __name__=="__main__":
    main()
