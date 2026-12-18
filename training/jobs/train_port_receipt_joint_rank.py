"""Rank what to receive at a port with identical payments and correlated future production."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np
from dataclasses import replace
from functools import lru_cache
from planning_certified_finish import initial, steps
from planning_economy_beam import access
from simulator import Action, COSTS, available_road_sites, bank_rate
from train_project_menu_rank import pay, rates
import train_substitute_counter_rank as c

BAND=36147000
BOARDS=90
CAP={"fit":36,"hold":24}
ARMS=("incumbent","marginal","joint")
KINDS=("city","settlement","road","buy")
FEATS=("turn","own_score","rival_score","hand","port_rate","give","receipt",
       "joint_city","joint_settlement","joint_road","joint_buy",
       "marginal_city","marginal_settlement","marginal_road","marginal_buy",
       "immediate","prior")


def schedule(seed, boards=BOARDS):
    return {k:[(seed+o+i,i%6,s,t) for i in range(boards) for s in range(4) for t in (False,True)]
            for k,o in (("fit",0),("hold",2000))}


def project_types(v):
    p=v.seat
    return ("city" if (p,1) in v.buildings and v.buildings.count((p,2))<4 else None,
            "settlement" if access(v.buildings,v.roads,p) else None,
            "road" if available_road_sites(v.buildings,v.roads,p) else None,
            "buy" if v.development_remaining else None)


@lru_cache(maxsize=2048)
def probability(counts, needs):
    joint=[]
    marginal=[]
    for missing in needs:
        if missing is None:
            joint.append(0.)
            marginal.append(0.)
            continue
        relevant=[i for i,n in enumerate(missing) if n]
        j=0
        m=[0]*len(relevant)
        for gain,n in counts:
            shown=[gain[i]>=missing[i] for i in relevant]
            j+=n*all(shown)
            for i,good in enumerate(shown):
                m[i]+=n*good
        joint.append(j/1296)
        marginal.append(float(np.prod([n/1296 for n in m])))
    return joint,marginal


def correlated_dice(v,node):
    tally=Counter()
    for w,x,left in rates(v,node):
        for t,y,_ in rates(v,replace(node,bank=tuple(left))):
            tally[tuple(a+b for a,b in zip(x,y,strict=True))]+=w*t
    if sum(tally.values())!=1296:
        raise ValueError("Incorrect dice distribution")
    return tuple(sorted(tally.items()))


def menu(bot,v,a,i):
    p=v.seat
    if (v.phase!="main" or v.offer is not None or a.kind!="bank" or v.turn<12 or
            not 3<=v.scores[p]<=8 or max(v.scores)>=9 or bot.score(v,a)>=100):
        return None
    give=a.args[0]
    legal=[b for b in v.actions if b.kind=="bank" and b.args[0]==give]
    if len(legal)<2 or any(bot.score(v,b)>=100 for b in legal):
        return None
    root=initial(v)
    pr=project_types(v)
    rate=bank_rate(v.board.ports,v.buildings,p,give)
    if rate>=4:
        return None
    prior=bot.score(v,a)
    positions={}
    for b in legal:
        node=pay(v,root,b)
        needs=tuple(tuple(max(0,k-n) for k,n in zip(COSTS[g],node.hand,strict=True)) if g else None for g in pr)
        counts=correlated_dice(v,node)
        j,m=probability(counts,needs)
        direct=sum(n is not None and not any(n) for n in needs)
        r=b.args[1]
        x=[v.turn/100,v.scores[p]/10,max(v.scores)/10,sum(v.hand)/12,rate/4,give/4,r/4,
           *j,*m,direct/4,(bot.score(v,b)-prior)/16]
        # A common objective, without letting the easiest recipe dominate all others.
        w=(1.,1.,.25,.45)
        positions[b]=dict(action=[b.kind,b.args],x=x,joint=sum(a*b for a,b in zip(w,j)),
                          marginal=sum(a*b for a,b in zip(w,m)),prior=bot.score(v,b),
                          pay=rate,debited=node.hand[give],receipt=node.hand[r])
    joint=max(legal,key=lambda a:(positions[a]["joint"],positions[a]["prior"],-a.args[1]))
    marginal=max(legal,key=lambda a:(positions[a]["marginal"],positions[a]["prior"],-a.args[1]))
    if joint==marginal:
        return None
    return dict(step=i,turn=v.turn,seat=p,arms=[positions[b] for b in (a,marginal,joint)],
                give=give,amount=rate)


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
    turn=menu["turn"]
    built=Counter()
    s.advance(action)
    for _ in range(20000):
        if g.winner is not None:
            return dict(win=int(g.winner==p),turn=g.turn,built=dict(built))
        b,v=s.decision()
        a=b.choose(v)
        if v.seat==p and v.turn<=turn+4 and a.kind in KINDS:
            built[a.kind]+=1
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
    keys=[int(c.stable("port-receive-correlated-v1",r["job"],i,j)[:15],16) for j in range(c.TAPES)]
    memo=c.memory(sim)
    out=[]
    for key in keys:
        evaluated={a:branch(sim,memo,a,key,m) for a in dict.fromkeys(actions)}
        out.append([evaluated[a] for a in actions])
    return dict(row=r,menu=m,keys=keys,outcomes=out)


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
            o["joint_votes"]+=j==2
            for i,t in enumerate(r["outcomes"]):
                half=str(i//2+1)
                o["tapes"]+=1
                o["wins"]+=t[j]["win"]
                o["wins_"+half]+=t[j]["win"]
                o["points_built"]+=sum(t[j]["built"].get(k,0) for k in ("city","settlement"))
                o["all_built"]+=sum(t[j]["built"].values())
    return results


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--seed",type=int,default=BAND)
    p.add_argument("--boards",type=int,default=BOARDS)
    a=p.parse_args()
    if a.boards<6 or a.boards>=2000 or a.boards%6:
        p.error("boards must be complete six-order blocks below 2,000")
    docs=Path("docs")
    cat={x["id"]:x for x in json.loads((docs/"bots.json").read_text())}
    champ=(docs/cat[c.CONTROL]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=c.PIN:
        raise ValueError("Wrong incumbent")
    jobs=schedule(a.seed,a.boards)
    meta=dict(seed=a.seed,boards=a.boards,base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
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
                branches=c.TAPES*sum(len({tuple(q["action"][1]) for q in z["menu"]["arms"]}) for rows in labels.values() for z in rows))
    c.save(a.output,report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
