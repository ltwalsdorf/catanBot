"""Compare same-victim robber hexes using post-theft recipe funding forecasts."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np
from board import TILES
from simulator import Action, COSTS, covers
from planning_certified_finish import initial
from train_project_menu_rank import rates
from weighted_bot import position_build_objectives
from planning_economy_beam import access
from simulator import available_road_sites
import train_substitute_counter_rank as c

BAND=36547000
BOARDS=72
CAP={"fit":36,"hold":24}
ARMS=("incumbent","leader","recipe")
FEATS=("turn","own_score","leader_score","victim_score","leader_hand","leader_turn",
       "self_block","leader_block","victim_block","field_block","nonleader_block","resource_stock",
       "leader_city","leader_settlement","prior","fund_city","fund_settlement","fund_buy","fund_road","posterior_covered")


def schedule(seed):
    return {k:[(seed+o+i,i%6,s,t) for i in range(BOARDS) for s in range(4) for t in (False,True)]
            for k,o in (("fit",0),("hold",2000))}


def tile_income(v,t):
    z=[0.,0.,0.,0.]
    if not v.board.numbers[t]:
        return z
    w=(6-abs(7-v.board.numbers[t]))/36
    for q in TILES[t]:
        if v.buildings[q] is not None:
            seat,n=v.buildings[q]
            z[seat]+=n*w
    return z


RECIPES=("city","settlement","buy","road")
WEIGHTS=(1.,1.,.45,.25)


def posterior(hands, stolen):
    samples=sorted(hands.items(),key=lambda z:(-z[1],z[0]))[:16]
    total=sum(w for _,w in samples)
    if total<=0:
        return (),0.
    out=Counter()
    for h,w in samples:
        if stolen and sum(h):
            for r,n in enumerate(h):
                if n:
                    reduced=tuple(x-int(r==i) for i,x in enumerate(h))
                    out[reduced]+=w*n/sum(h)/total
        else:
            out[tuple(h)]+=w/total
    return tuple(out.items()),total


def funding(v,leader,tile,hands):
    topics=dict(position_build_objectives(v.buildings,v.roads,leader))
    if not access(v.buildings,v.roads,leader):
        topics.pop("settlement",None)
    if not available_road_sites(v.buildings,v.roads,leader):
        topics.pop("road",None)
    v=replace(v,seat=leader,robber=tile)
    claims=tuple((w,gain) for w,gain,_ in rates(v,initial(v)))
    result=[]
    for k in RECIPES:
        if k not in topics or (k=="buy" and not v.development_remaining):
            result.append(0.)
        else:
            result.append(sum(w*mass/36 for w,gain in claims for hand,mass in hands
                              if covers(tuple(x+y for x,y in zip(hand,gain,strict=True)),COSTS[k])))
    return result


def menu(bot,v,a,i):
    p=v.seat
    if v.phase!="robber" or a.kind!="robber" or a not in v.actions or v.turn<12:
        return None
    tile,victim=a.args
    if victim is None or v.scores[p]>=9:
        return None
    opponents=[q for q in range(4) if q!=p]
    leader=max(opponents,key=lambda q:(v.scores[q],-((q-p)%4)))
    if not 5<=v.scores[leader]<=9:
        return None
    legal=[b for b in v.actions if b.kind=="robber" and b.args[1]==victim]
    if len(legal)<2:
        return None
    hands,mass=posterior(bot.beliefs(leader),leader==victim)
    if not hands or mass<.55:
        return None
    before=tile_income(v,v.robber)
    points={b:bot.score(v,b) for b in legal}
    positions={}
    for b in legal:
        t=b.args[0]
        after=tile_income(v,t)
        block=[x-y for x,y in zip(after,before,strict=True)]
        other=sum(block[q] for q in opponents if q!=leader)
        own=block[p]
        tile_res=v.board.resources[t]
        vscore=v.scores[victim]
        leader_hand=v.hand_sizes[leader]
        leader_one=sum(v.buildings[q]==(leader,1) for q in TILES[t])
        leader_two=sum(v.buildings[q]==(leader,2) for q in TILES[t])
        # Same victim controls initial theft. Differences come from future board income.
        leader_merit=block[leader]*(1+.12*(v.scores[leader]-5))-.95*own
        goals=funding(v,leader,t,hands)
        # Block the forecasted recipe menu, while charging a small own-income cost.
        recipe_merit=-sum(x*w for x,w in zip(goals,WEIGHTS,strict=True))-.22*own
        x=[v.turn/100,v.scores[p]/10,v.scores[leader]/10,vscore/10,leader_hand/12,
           ((leader-p)%4)/4,own,block[leader],block[victim],sum(block[q] for q in opponents),
           other,v.bank[tile_res]/19 if tile_res is not None else 0.,
           leader_two/3,leader_one/3,(points[b]-points[a])/15,*goals,mass]
        positions[b]=dict(action=[b.kind,b.args],x=x,leader=leader_merit,recipe=recipe_merit)
    pressure=max(legal,key=lambda b:(positions[b]["leader"],points[b],-b.args[0]))
    broad=max(legal,key=lambda b:(positions[b]["recipe"],points[b],-b.args[0]))
    if pressure==broad:
        return None
    return dict(step=i,turn=v.turn,seat=p,victim=victim,leader=leader,arms=[positions[b] for b in (a,pressure,broad)])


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
    leader=menu["leader"]
    turn=menu["turn"]
    horizon=turn+(leader-p)%4
    watch_until=turn+4
    at=len(g.events)
    s.advance(action)
    stolen=next(e.data[2] for e in g.events[at:] if e.kind=="stolen_resource")
    builds=[0]*4
    gain=[0]*4
    for _ in range(20000):
        if g.winner is not None:
            return dict(win=int(g.winner==p),turn=g.turn,winner=g.winner,stolen=stolen,
                        leader_finish=int(g.winner==leader and g.turn<=horizon),
                        focal_builds=builds[p],leader_builds=builds[leader],gain=gain)
        b,v=s.decision()
        a=b.choose(v)
        at=len(g.events)
        s.advance(a)
        if v.turn<=watch_until:
            for e in g.events[at:]:
                if e.kind=="gain":
                    seat,cards=e.data
                    gain[seat]+=sum(cards)
                if e.kind=="build" and e.data[1] in ("city","settlement"):
                    builds[e.data[0]]+=1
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
    keys=[int(c.stable("same-victim-recipe-forecast-v1",r["job"],i,j)[:15],16) for j in range(c.TAPES)]
    memo=c.memory(sim)
    out=[]
    for key in keys:
        branches={a:branch(sim,memo,a,key,m) for a in dict.fromkeys(actions)}
        out.append([branches[a] for a in actions])
    return dict(row=r,menu=m,keys=keys,outcomes=out)


def x(m,j):
    return [1.,*(a-b for a,b in zip(m["arms"][j]["x"],m["arms"][0]["x"],strict=True))]


def fit(rows,risk):
    fit_x=[]
    fit_y=[]
    for r in rows:
        for j in (1,2):
            fit_x.append(x(r["menu"],j))
            fit_y.append(np.mean([t[j]["win"]-t[0]["win"]-risk*(t[j]["leader_builds"]-t[0]["leader_builds"]) for t in r["outcomes"]]))
    z=np.asarray(fit_x)
    scale=np.maximum(.08,np.sqrt(np.mean(z*z,axis=0)))
    z=z/scale
    w=np.linalg.solve(z.T@z/len(z)+.35*np.eye(z.shape[1]),z.T@np.array(fit_y)/len(z))
    return dict(scale=scale.tolist(),coeff=w.tolist(),risk=risk)


def decide(m,model):
    v=(np.array([x(m,j) for j in (1,2)])/model["scale"])@model["coeff"]
    j=int(np.argmax(v))
    return j+1 if v[j]>=.035 else 0


def measure(rows,models):
    results={}
    for r in rows:
        g=results.setdefault(str(r["row"]["job"][3]).lower(),{k:Counter() for k in (*ARMS,*models)})
        m=r["menu"]
        for k,j in (dict(zip(ARMS,range(3)))|{k:decide(m,z) for k,z in models.items()}).items():
            o=g[k]
            o["menus"]+=1
            o["edits"]+=m["arms"][j]["action"]!=m["arms"][0]["action"]
            o["recipe_votes"]+=j==2
            for i,t in enumerate(r["outcomes"]):
                half=str(i//2+1)
                o["tapes"]+=1
                o["wins"]+=t[j]["win"]
                o["wins_"+half]+=t[j]["win"]
                for f in ("leader_finish","focal_builds","leader_builds"):
                    o[f]+=t[j][f]
                o["focal_gain"]+=t[j]["gain"][m["seat"]]
                o["leader_gain"]+=t[j]["gain"][m["leader"]]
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
    models={}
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
                    models={k:fit(labels["fit"],w) for k,w in (("terminal",0.),("deny_build",.12))}
                    f=a.output.with_suffix(".model.json")
                    c.save(f,models)
                    hashes["model"]=sha256(f.read_bytes()).hexdigest()
                    print("model frozen",hashes["model"],flush=True)
    held=measure(labels.get("hold",[]),models)
    passed=enough and all(g["deny_build"]["edits"]>=5 and g["deny_build"]["wins"]>
             max(g[k]["wins"] for k in (*ARMS,"terminal")) and all(g["deny_build"]["wins_"+h]>=g["incumbent"]["wins_"+h]
             for h in ("1","2")) for g in held.values())
    report=dict(meta=meta,counts=counts,hashes=hashes,supported=enough,held=held,diagnostic_pass=passed,
                branches=c.TAPES*sum(len({tuple(a["action"][1]) for a in z["menu"]["arms"]}) for rows in labels.values() for z in rows))
    c.save(a.output,report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
