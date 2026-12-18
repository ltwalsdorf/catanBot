"""Rank Year of Plenty bundles for an immediate point or a joint funded mixed pair."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np
from planning_certified_finish import initial, score, steps
from planning_economy_beam import access
from planning_v2 import production
from simulator import Action, COSTS, covers
from train_project_menu_rank import pay
import train_substitute_counter_rank as c

BAND=36647000
BOARDS=102
CAP={"fit":36,"hold":24}
ARMS=("incumbent","immediate","mixed")
KINDS=("city","settlement","road","buy")
FEATS=("turn","own_score","rival_score","hand","direct_points","point_income","has_pair",
       "pair_points","pair_income","pair_hand","pair_sites","prior")


def schedule(seed):
    return {k:[(seed+o+i,i%6,s,t) for i in range(BOARDS) for s in range(4) for t in (False,True)]
            for k,o in (("fit",0),("hold",2000))}


def packed(a):
    return [a.kind,a.args]


def feasible(v,node,can_buy=True):
    yield from steps(node,v.seat,v.board,bank=False)
    if can_buy and v.development_remaining and covers(node.hand,COSTS["buy"]):
        yield Action("buy")


def plans(v,card):
    p=v.seat
    root=pay(v,initial(v),card)
    solo=[]
    pairs=[]
    immediate=list(feasible(v,root))
    for a in immediate:
        node=pay(v,root,a)
        point=score(node,p)-v.scores[p]
        quality=(point,sum(production(v.board,node.buildings,v.robber)[p]),sum(node.hand))
        if a.kind in ("city","settlement"):
            solo.append((quality,a))
        for b in feasible(v,node,v.development_remaining>int(a.kind=="buy")):
            if a.kind==b.kind or not ({a.kind,b.kind}&{"city","settlement"}):
                continue
            end=pay(v,node,b)
            value=(score(end,p)-v.scores[p],sum(production(v.board,end.buildings,v.robber)[p]),
                   sum(end.hand),len(access(end.buildings,end.roads,p)))
            pairs.append((value,(a,b)))
    point=max(solo,key=lambda q:(q[0],q[1].kind,q[1].args),default=None)
    pair=max(pairs,key=lambda q:(q[0],tuple((a.kind,a.args) for a in q[1])),default=None)
    # Keep every exact same-turn terminal action under the incumbency guard.
    if (point and point[0][0]+v.scores[p]>=10) or (pair and pair[0][0]+v.scores[p]>=10):
        return None
    return point,pair


def menu(bot,v,a,i):
    p=v.seat
    if (v.phase!="main" or v.offer is not None or a.kind!="plenty" or v.turn<12 or
            not 3<=v.scores[p]<=8 or max(v.scores)>=9 or sum(a.args)!=2 or bot.score(v,a)>=100):
        return None
    choices=[b for b in v.actions if b.kind=="plenty" and sum(b.args)==2]
    data={}
    prior=bot.score(v,a)
    root=initial(v)
    if any(z.kind in ("city","settlement") for z in feasible(v,root)):
        return None
    for b in choices:
        if bot.score(v,b)>=100:
            return None
        paths=plans(v,b)
        if paths is None:
            return None
        point,pair=paths
        data[b]=(point,pair)
    direct=[(u[0],bot.score(v,b),b) for b,(u,_) in data.items() if u]
    mixed=[(u[0],bot.score(v,b),b) for b,(_,u) in data.items() if u]
    if not direct or not mixed:
        return None
    point=max(direct,key=lambda z:(z[0],z[1],z[2].args))[2]
    pair=max(mixed,key=lambda z:(z[0],z[1],z[2].args))[2]
    if point==pair:
        return None
    arms=[]
    for b in (a,point,pair):
        q,r=data[b]
        qv=q[0] if q else (0,0,0)
        rv=r[0] if r else (0,0,0,0)
        x=[v.turn/100,v.scores[p]/10,max(v.scores)/10,sum(v.hand)/12,qv[0]/3,qv[1],
           int(bool(r)),rv[0]/3,rv[1],rv[2]/12,rv[3]/10,(bot.score(v,b)-prior)/12]
        arms.append(dict(action=packed(b),x=x,point=[packed(q[1])] if q else [],
                         pair=[packed(k) for k in r[1]] if r else []))
    return dict(step=i,turn=v.turn,seat=p,arms=arms)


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


def branch(sim,memo,action,key,menu):
    s=deepcopy(sim,dict(memo))
    g=s.game
    g.dice=c.dice(key^0x9E3D12B9)
    c.sampled_future(g,key^0xAE83143E)
    p=menu["seat"]
    actions=[]
    s.advance(action)
    for _ in range(20000):
        if g.winner is not None:
            return dict(win=int(g.winner==p),turn=g.turn,actions=actions)
        b,v=s.decision()
        a=b.choose(v)
        if v.seat==p and v.turn==menu["turn"] and a.kind in KINDS:
            actions.append(packed(a))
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
    keys=[int(c.stable("plenty-paid-pair-v1",r["job"],i,j)[:15],16) for j in range(c.TAPES)]
    memo=c.memory(sim)
    all_out=[]
    for key in keys:
        unique={a:branch(sim,memo,a,key,m) for a in dict.fromkeys(actions)}
        all_out.append([unique[a] for a in actions])
    return dict(row=r,menu=m,keys=keys,outcomes=all_out)


def x(m,j):
    return [1.,*(a-b for a,b in zip(m["arms"][j]["x"],m["arms"][0]["x"],strict=True))]


def fit(rows):
    fit_x=[]
    fit_y=[]
    for r in rows:
        for j in (1,2):
            fit_x.append(x(r["menu"],j))
            fit_y.append(np.mean([t[j]["win"]-t[0]["win"] for t in r["outcomes"]]))
    z=np.asarray(fit_x)
    scale=np.maximum(.08,np.sqrt(np.mean(z*z,axis=0)))
    z=z/scale
    w=np.linalg.solve(z.T@z/len(z)+.35*np.eye(z.shape[1]),z.T@np.array(fit_y)/len(z))
    return dict(scale=scale.tolist(),coeff=w.tolist())


def decide(m,model):
    v=(np.array([x(m,j) for j in (1,2)])/model["scale"])@model["coeff"]
    j=int(np.argmax(v))
    return j+1 if v[j]>=.035 else 0


def measure(rows,model):
    results={}
    for r in rows:
        g=results.setdefault(str(r["row"]["job"][3]).lower(),{k:Counter() for k in (*ARMS,"rank")})
        m=r["menu"]
        for k,j in (dict(zip(ARMS,range(3)))|{"rank":decide(m,model)}).items():
            o=g[k]
            o["menus"]+=1
            o["edits"]+=m["arms"][j]["action"]!=m["arms"][0]["action"]
            o["mixed_votes"]+=j==2
            pair=[c.freeze(a) for a in m["arms"][j]["pair"]]
            goal=[c.freeze(a) for a in m["arms"][j]["point"]]
            for i,t in enumerate(r["outcomes"]):
                half=str(i//2+1)
                o["tapes"]+=1
                o["wins"]+=t[j]["win"]
                o["wins_"+half]+=t[j]["win"]
                acts=[c.freeze(a) for a in t[j]["actions"]]
                o["direct_points"]+=sum(a[0] in ("city","settlement") for a in acts)
                o["point_plan_executed"]+=bool(goal and goal[0] in acts)
                o["pair_plan_executed"]+=bool(pair and all(a in acts for a in pair))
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
    model=None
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
                    model=fit(labels[k])
                    f=a.output.with_suffix(".model.json")
                    c.save(f,model)
                    hashes["model"]=sha256(f.read_bytes()).hexdigest()
                    print("model frozen",hashes["model"],flush=True)
    held=measure(labels.get("hold",[]),model)
    passed=enough and all(g["rank"]["edits"]>=4 and g["rank"]["wins"]>
             max(g[k]["wins"] for k in ARMS) and all(g["rank"]["wins_"+h]>=g["incumbent"]["wins_"+h]
             for h in ("1","2")) for g in held.values())
    report=dict(meta=meta,counts=counts,hashes=hashes,supported=enough,held=held,diagnostic_pass=passed,
                branches=c.TAPES*sum(len({tuple(a["action"][1]) for a in z["menu"]["arms"]}) for rows in labels.values() for z in rows))
    c.save(a.output,report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
