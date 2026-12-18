"""Cross equal-cost paid roads with symmetric next-turn project realization."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np
from board import TOUCHES
from planning_economy_beam import access
from simulator import Action, available_road_sites, longest_road
import train_substitute_counter_rank as c

from simulator import COSTS, covers
from train_road_portfolio_proposals import rates

BAND=36347000
BOARDS=96
CAP={"fit":32,"hold":24}
ARMS=("incumbent","alternate","incumbent_commit","alternate_commit")
FEATS=("turn","own_score","rival_score","hand","site_value","depth","contested","longest","prior")


def schedule(seed):
    return {k:[(seed+o+i,i%6,s,t) for i in range(BOARDS) for s in range(4) for t in (False,True)]
            for k,o in (("fit",0),("hold",2000))}


def paths(v,road,current):
    p=v.seat
    roads=list(v.roads)
    roads[road.args[0]]=p
    r=tuple(roads)
    targets={s:None for s in set(access(v.buildings,r,p))-current}
    for e in available_road_sites(v.buildings,r,p):
        roads[e]=p
        for q in set(access(v.buildings,tuple(roads),p))-current:
            targets.setdefault(q,e)
        roads[e]=None
    return targets,r


def menu(bot,v,a,i):
    p=v.seat
    if (v.phase!="main" or v.offer is not None or a.kind!="road" or v.turn<8 or
            not 3<=v.scores[p]<=8 or max(v.scores)>=9 or v.roads.count(p)>12 or
            v.buildings.count((p,1))>=5):
        return None
    legal=[b for b in v.actions if b.kind=="road"]
    if len(legal)<2 or any(bot.score(v,b)>=100 for b in legal):
        return None
    current=set(access(v.buildings,v.roads,p))
    opponent_sites=set().union(*(set(access(v.buildings,v.roads,q)) for q in range(4) if q!=p))
    prior=bot.score(v,a)
    options={}
    for b in legal:
        targets,roads=paths(v,b,current)
        options[b]=[]
        for site,edge in targets.items():
            depth=int(edge is not None)
            val=rates(v,site)-2.5*depth-.8*(site in opponent_sites)
            x=[v.turn/100,v.scores[p]/10,max(v.scores)/10,sum(v.hand)/12,val/18,depth,
               int(site in opponent_sites),longest_road(v.buildings,roads,p)/12,(bot.score(v,b)-prior)/18]
            options[b].append((val,-site,dict(action=[b.kind,b.args],site=site,edge=edge,x=x)))
    if not options[a]:
        return None
    _,__,anchor=max(options[a],key=lambda t:t[:2])
    others=[q for b,L in options.items() for q in L if b!=a and q[2]["site"]!=anchor["site"]
            and q[2]["x"][5]==anchor["x"][5]]
    if not others:
        return None
    _,__,alternate=max(others,key=lambda t:(t[0],t[1],-t[2]["action"][1][0]))
    return dict(step=i,turn=v.turn,seat=p,arms=[anchor,alternate])


def census(job):
    sim=c.source(*job)
    selected=None
    count=0
    for i in range(20000):
        if sim.game.winner is not None:
            return dict(job=job,selected=selected,count=count)
        b,v=sim.decision()
        prior=c.locked(b)
        a=b.choose(v)
        if v.seat==job[2] and not prior and not c.locked(b):
            m=menu(b,v,a,i)
            if m:
                count+=1
                tok=c.stable(job,i)
                if not selected or tok<selected["token"]:
                    selected=dict(step=i,token=tok,digest=c.stable(m))
        sim.advance(a)
    raise ValueError("Unfinished source game")


def plan(rows,cap):
    out=[]
    for strict in (False,True):
        pool=[z for z in rows if z["job"][3]==strict and z["selected"]]
        selected=[]
        for _ in range(min(cap,len(pool))):
            r=min(pool,key=lambda r:(sum(z["job"][0]==r["job"][0] for z in selected),
                                     sum(z["job"][2]==r["job"][2] for z in selected),r["selected"]["token"]))
            pool.remove(r)
            selected.append(dict(job=r["job"],**r["selected"]))
        out.extend(selected)
    return out


def project(v,idea):
    """At the next own main phase, use at most one funded road and one settlement."""
    p=v.seat
    site=idea["site"]
    settle=Action("settlement",(site,))
    if settle in v.actions:
        return (settle,)
    e=idea["edge"]
    road=Action("road",(e,))
    if e is None or road not in v.actions:
        return ()
    if not covers(v.hand,tuple(a+b for a,b in zip(COSTS["road"],COSTS["settlement"],strict=True))):
        return ()
    r=list(v.roads)
    r[e]=p
    return (road,settle) if site in access(v.buildings,tuple(r),p) else ()


def branch(sim,memo,idea,commit,key,menu):
    s=deepcopy(sim,dict(memo))
    g=s.game
    g.dice=c.dice(key^0x9E3D12B9)
    c.sampled_future(g,key^0xAE83143E)
    p=menu["seat"]
    deadline=menu["turn"]+4
    first=Action(*c.freeze(idea["action"]))
    target=Action("settlement",(idea["site"],))
    s.advance(first)
    start=False
    queue=[]
    forced=0
    executed=0
    finish_turn=None
    funded=False
    for _ in range(20000):
        if g.winner is not None:
            return dict(win=int(g.winner==p),turn=g.turn,forced=forced,executed=executed,
                        target_turn=finish_turn,funded=funded)
        b,v=s.decision()
        prior=c.locked(b)
        a=b.choose(v)
        if v.seat==p and v.turn==deadline and v.phase=="main" and v.offer is None:
            guard=prior or c.locked(b) or (a.kind in ("road","city","settlement","bank","buy") and b.score(v,a)>=100)
            if not start:
                start=True
                candidate=project(v,idea)
                funded=bool(candidate)
                if commit and not guard and finish_turn is None:
                    queue=list(candidate)
            if queue:
                if guard or queue[0] not in v.actions:
                    queue.clear()
                else:
                    follow=queue.pop(0)
                    forced+=a!=follow
                    executed+=1
                    a=follow
        if v.seat==p and a==target and finish_turn is None:
            finish_turn=v.turn
        s.advance(a)
    raise ValueError("Unfinished continuation")


def label(r):
    sim=c.source(*r["job"])
    for i in range(r["step"]+1):
        b,v=sim.decision()
        prior=c.locked(b)
        a=b.choose(v)
        if i<r["step"]:
            sim.advance(a)
    m=menu(b,v,a,i)
    if not m or prior or c.locked(b) or c.stable(m)!=r["digest"]:
        raise ValueError("Wrong frozen menu")
    actions=[Action(*c.freeze(a["action"])) for a in m["arms"]]
    for a in actions:
        sim.game.validate(a)
    keys=[int(c.stable("next-turn-settlement-v1",r["job"],i,j)[:15],16) for j in range(c.TAPES)]
    memo=c.memory(sim)
    return dict(row=r,menu=m,keys=keys,outcomes=[[branch(sim,memo,idea,commit,key,m) for commit in (False,True) for idea in m["arms"]] for key in keys])


def x(m):
    return [1.,*(a-b for a,b in zip(m["arms"][1]["x"],m["arms"][0]["x"],strict=True))]


def fit(rows):
    z=np.asarray([x(r["menu"]) for r in rows])
    y=np.asarray([[np.mean([t[j+1]["win"]-t[j]["win"] for t in r["outcomes"]])
                    for j in (0,2,)] for r in rows])
    scale=np.maximum(.08,np.sqrt(np.mean(z*z,axis=0)))
    z=z/scale
    w=np.linalg.solve(z.T@z/len(z)+.35*np.eye(z.shape[1]),z.T@y/len(z))
    return {k:dict(scale=scale.tolist(),coeff=w[:,i].tolist()) for i,k in enumerate(("normal","commit"))}


def decide(m,model):
    return int((np.asarray(x(m))/model["scale"])@model["coeff"]>=.035)


def measure(rows,models):
    results={}
    for r in rows:
        m=r["menu"]
        g=results.setdefault(str(r["row"]["job"][3]).lower(),{k:Counter() for k in (*ARMS,"rank_normal","rank_commit")})
        votes=dict(zip(ARMS,range(4)))|{"rank_normal":decide(m,models["normal"]),
                                        "rank_commit":2+decide(m,models["commit"])}
        for k,j in votes.items():
            o=g[k]
            o["menus"]+=1
            o["edits"]+=j%2
            for t in r["outcomes"]:
                q=t[j]
                o["tapes"]+=1
                o["wins"]+=q["win"]
                o["forced"]+=q["forced"]
                o["executed"]+=q["executed"]
                o["funded_at_first_main"]+=q["funded"]
                o["target_by_next_turn"]+=q["target_turn"] is not None and q["target_turn"]<=m["turn"]+4
    return results


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--seed",type=int,default=BAND)
    a=p.parse_args()
    docs=Path("docs")
    cat={x["id"]:x for x in json.loads((docs/"bots.json").read_text())}
    champ=(docs/cat[c.CONTROL]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=c.PIN:
        raise ValueError("Wrong incumbent")
    jobs=schedule(a.seed)
    meta=dict(seed=a.seed,base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
              champion=c.PIN,graph=sha256(graph).hexdigest(),source=sha256(Path(__file__).read_bytes()).hexdigest(),
              simulator=sha256(Path("simulator.py").read_bytes()).hexdigest(),schedule=c.stable(jobs),
              features=FEATS,tapes=c.TAPES)
    raw,picks,labels,hashes={},{},{},{}
    models=None
    with ProcessPoolExecutor(a.workers,initializer=c.init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for k,v in jobs.items():
            raw[k]=[]
            for i,r in enumerate(pool.map(census,v,chunksize=2),1):
                raw[k].append(r)
                if i%88==0:
                    print(k,"census",i,len(v),flush=True)
            picks[k]=plan(raw[k],CAP[k])
        for k,v in (("census",raw),("plan",picks)):
            hashes[k]=c.write_raw(a.output.with_suffix(f".{k}.json.gz"),v)
        counts={k:{str(b).lower():sum(r["job"][3]==b for r in v) for b in (False,True)} for k,v in picks.items()}
        enough=all(min(g.values())>=8 for g in counts.values())
        print("frozen support",counts,enough,flush=True)
        if enough:
            for k in ("fit","hold"):
                labels[k]=[]
                for i,r in enumerate(pool.map(label,picks[k]),1):
                    labels[k].append(r)
                    if i%12==0:
                        print(k,"labels",i,len(picks[k]),flush=True)
                hashes[k]=c.write_raw(a.output.with_suffix(f".{k}.json.gz"),labels[k])
                if k=="fit":
                    models=fit(labels[k])
                    f=a.output.with_suffix(".model.json")
                    c.save(f,models)
                    hashes["model"]=sha256(f.read_bytes()).hexdigest()
                    print("model frozen",hashes["model"],flush=True)
    held=measure(labels.get("hold",[]),models)
    passed=enough and all(g["rank_commit"]["edits"]>=4 and g["rank_commit"]["forced"]>=6 and
           g["rank_commit"]["wins"]-max(g[k]["wins"] for k in ("incumbent","incumbent_commit","rank_normal"))
           >=.015*g["rank_commit"]["tapes"] for g in held.values())
    report=dict(meta=meta,counts=counts,hashes=hashes,supported=enough,held=held,diagnostic_pass=passed,
                branches=4*c.TAPES*sum(map(len,labels.values())))
    c.save(a.output,report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
