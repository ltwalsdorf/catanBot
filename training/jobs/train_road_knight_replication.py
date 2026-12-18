"""Fit an exact road-to-Knight timing decision from public board mechanisms."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np
import train_substitute_counter_rank as c
from simulator import Action, longest_road
from planning_v2 import production
from board import EDGES

BAND=35847000
BOARDS=120
CAP={"fit":36,"hold":24}
ARMS=("incumbent","alternate")
FEATS=("turn","score","leader","hand","road_length","road_rival","road_delta","road_target_gap",
       "next_army_gap","knight_stock","score_gap","road_claims_now","opposing_junction",
       "own_pips_recovered","max_leader_pips_blocked","best_joint_robber_gain","lead_gap")
BASIC=11


def menu(bot,v,a,i):
    p=v.seat
    knight=Action("knight")
    if (v.phase!="main" or v.offer is not None or v.turn<12 or v.scores[p]>=9
            or max(v.scores)>=10 or knight not in v.actions or a.kind!="road"):
        return None
    if max(bot.score(v,k) for k in (knight,a))>=100:
        return None
    lengths=[longest_road(v.buildings,v.roads,s) for s in range(4)]
    rival=max(l for seat,l in enumerate(lengths) if seat!=p)
    target=max(5,rival+1)
    next_army=max(3,1+max(k for seat,k in enumerate(v.knights_played) if seat!=p))-v.knights_played[p]-1
    roads=list(v.roads)
    edge=a.args[0]
    roads[edge]=p
    new_length=longest_road(v.buildings,roads,p)
    near=(v.road_award!=p and v.army_award!=p and new_length>lengths[p]
          and new_length>=target-1 and 0<=next_army<=1)
    before=production(v.board,v.buildings,v.robber)
    q=max((j for j in range(4) if j!=p),key=lambda j:(v.scores[j],-((j-p)%4)))
    changes=[]
    for t in range(len(v.board.resources)):
        if t==v.robber:
            continue
        after=production(v.board,v.buildings,t)
        changes.append((sum(after[p])-sum(before[p]),sum(before[q])-sum(after[q])))
    own=max(t[0] for t in changes)
    deny=max(t[1] for t in changes)
    joint=max(x+y for x,y in changes)
    opponent_junction=any(v.buildings[t] and v.buildings[t][0]!=p for t in EDGES[edge])
    x=[v.turn/100,v.scores[p]/10,max(v.scores)/10,sum(v.hand)/12,
       lengths[p]/10,rival/10,(new_length-lengths[p])/5,(target-new_length)/6,
       next_army/4,sum(k=="knight" for k,_ in v.development)/4,
       (bot.score(v,knight)-bot.score(v,a))/20,
       int(v.road_award!=p and new_length>=target),int(opponent_junction),
       own,deny,joint,(v.scores[q]-v.scores[p])/10]
    return dict(step=i,turn=v.turn,seat=p,group="road-first",near=near,
                moves=[(k.kind,k.args) for k in (a,knight)],x=x,
                current_tile=v.robber,edge=edge,road_claims_now=bool(x[11]))


def schedule(seed):
    return {k:[(seed+o+i,i%6,s,b) for i in range(BOARDS) for s in range(4) for b in (False,True)]
            for k,o in (("fit",0),("hold",2000))}


def census(job):
    s=c.source(*job)
    slots={}
    counts=Counter()
    for i in range(20000):
        if s.game.winner is not None:
            return dict(job=job,slots=slots,counts=dict(counts))
        b,v=s.decision()
        prior=c.locked(b)
        a=b.choose(v)
        if v.seat==job[2] and not prior and not c.locked(b):
            m=menu(b,v,a,i)
            if m:
                k=m["group"]
                counts[k]+=1
                counts["joint_near"]+=m["near"]
                token=c.stable(job,i,k)
                if k not in slots or token<slots[k]["token"]:
                    slots[k]=dict(step=i,token=token,digest=c.stable(m))
        s.advance(a)
    raise RuntimeError("Unfinished source")


def plan(rows,cap):
    out={}
    used=set()
    for strict in (False,True):
        for _ in range(cap):
            for k in ("road-first",):
                picks=out.setdefault(f"{str(strict).lower()}:{k}",[])
                pool=[r for r in rows if r["job"][3]==strict and k in r["slots"] and tuple(r["job"]) not in used]
                if not pool:
                    continue
                r=min(pool,key=lambda r:(sum(x["job"][0]==r["job"][0] for x in picks),
                                         sum(x["job"][2]==r["job"][2] for x in picks),
                                         r["slots"][k]["token"]))
                picks.append(dict(job=r["job"],group=k,**r["slots"][k]))
                used.add(tuple(r["job"]))
    return out


def branch(sim,memo,start,key,m):
    s=deepcopy(sim,dict(memo))
    g=s.game
    g.dice=c.dice(key^0x1E82B514)
    c.sampled_future(g,key^0xB7DC512)
    p=m["seat"]
    old=(g.road_award,g.army_award)
    s.advance(start)
    award=[None,None]
    edge_turn=None
    blocked_turn=None
    robber_tile=None
    knight_turn=g.turn if start.kind=="knight" else None
    for _ in range(20000):
        for j,h in enumerate((g.road_award,g.army_award)):
            if h==p and old[j]!=p and award[j] is None:
                award[j]=g.turn
        e=g.roads[m["edge"]]
        if e==p and edge_turn is None:
            edge_turn=g.turn
        if e is not None and e!=p and blocked_turn is None:
            blocked_turn=g.turn
        if g.winner is not None:
            return dict(win=int(g.winner==p),turn=g.turn,edge_turn=edge_turn,
                        rival_edge_turn=blocked_turn,robber_tile=robber_tile,
                        knight_turn=knight_turn,award=award)
        b,v=s.decision()
        a=b.choose(v)
        if v.seat==p and v.turn==m["turn"]:
            if a.kind=="knight" and knight_turn is None:
                knight_turn=v.turn
            if a.kind=="robber" and robber_tile is None:
                robber_tile=a.args[0]
        s.advance(a)
    raise RuntimeError("Incomplete matched branch")


def label(r):
    s=c.source(*r["job"])
    for i in range(r["step"]+1):
        b,v=s.decision()
        prior=c.locked(b)
        a=b.choose(v)
        if i<r["step"]:
            s.advance(a)
    m=menu(b,v,a,i)
    if prior or c.locked(b) or not m or c.stable(m)!=r["digest"]:
        raise ValueError("Unplanned decision")
    alt=Action(*c.freeze(m["moves"][1]))
    s.game.validate(alt)
    keys=[int(c.stable("road-knight-replication-v1",r["job"],i,k)[:15],16) for k in range(c.TAPES)]
    memo=c.memory(s)
    return dict(row=r,menu=m,keys=keys,outcomes=[
        [branch(s,memo,a,key,m),branch(s,memo,alt,key,m)] for key in keys])


def fit(rows,features):
    x=np.asarray([[1.,*r["menu"]["x"][:features]] for r in rows])
    y=np.asarray([np.mean([b["win"]-a["win"] for a,b in r["outcomes"]]) for r in rows])
    scale=np.maximum(.08,np.sqrt(np.mean(x*x,axis=0)))
    x=x/scale
    w=np.linalg.solve(x.T@x/len(x)+.35*np.eye(x.shape[1]),x.T@y/len(x))
    return dict(features=features,scale=scale.tolist(),coeff=w.tolist())


def selection(m,model):
    x=np.array([1.,*m["x"][:model["features"]]])/model["scale"]
    return int(x@model["coeff"]>=.035)


def measure(rows,models):
    out={}
    for r in rows:
        tag=str(r["row"]["job"][3]).lower()
        z=out.setdefault(tag,{k:Counter() for k in (*ARMS,*models)})
        for k,j in (dict(zip(ARMS,range(3)))|{k:selection(r["menu"],m) for k,m in models.items()}).items():
            v=z[k]
            v["menus"]+=1
            v["near_menus"]+=r["menu"]["near"]
            v["edits"]+=j!=0
            for t in r["outcomes"]:
                q=t[j]
                v["tapes"]+=1
                v["wins"]+=q["win"]
                turn=r["menu"]["turn"]
                v["edge_same_turn"]+=q["edge_turn"]==turn
                v["rival_edge_next_lap"]+=q["rival_edge_turn"] is not None and q["rival_edge_turn"]<=turn+4
                v["knight_same_turn"]+=q["knight_turn"]==turn
                v["award_road_now_menus"]+=r["menu"]["road_claims_now"]
                for i,kind in enumerate(("road","army")):
                    v[kind+"_next_lap"]+=q["award"][i] is not None and q["award"][i]<=r["menu"]["turn"]+4
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--seed",type=int,default=BAND)
    a=p.parse_args()
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    champ=(docs/cat[c.CONTROL]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=c.PIN:
        raise ValueError("Wrong control")
    jobs=schedule(a.seed)
    meta=dict(seed=a.seed, base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
              champion=c.PIN,graph=sha256(graph).hexdigest(),
              simulator=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              source=sha256(Path(__file__).read_bytes()).hexdigest(),schedule=c.stable(jobs),features=FEATS)
    raw,picks,labels,models,hashes={},{},{},{},{}
    with ProcessPoolExecutor(a.workers,initializer=c.init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for k,v in jobs.items():
            raw[k]=[]
            for i,r in enumerate(pool.map(census,v,chunksize=2),1):
                raw[k].append(r)
                if i%80==0:
                    print(k,"census",i,len(v),flush=True)
            picks[k]=plan(raw[k],CAP[k])
        for k,v in (("census",raw),("plan",picks)):
            hashes[k]=c.write_raw(a.output.with_suffix(f".{k}.json.gz"),v)
        counts={k:{g:len(v) for g,v in x.items()} for k,x in picks.items()}
        enough=all(sum(v for k,v in x.items() if k.startswith(b))>=12
                   for x in counts.values() for b in ("false","true"))
        print("frozen support",counts,enough,flush=True)
        if enough:
            for k in ("fit","hold"):
                rows=[r for group in picks[k].values() for r in group]
                labels[k]=[]
                for i,r in enumerate(pool.map(label,rows),1):
                    labels[k].append(r)
                    if i%16==0:
                        print(k,"labels",i,len(rows),flush=True)
                hashes[k]=c.write_raw(a.output.with_suffix(f".{k}.json.gz"),labels[k])
                if k=="fit":
                    models={k:fit(labels["fit"],n) for k,n in (("basic",BASIC),("mechanism",len(FEATS)))}
                    path=a.output.with_suffix(".model.json")
                    c.save(path,models)
                    hashes["model"]=sha256(path.read_bytes()).hexdigest()
                    print("model frozen",hashes["model"],flush=True)
    held=measure(labels.get("hold",[]),models)
    ok=enough and all(g["mechanism"]["edits"]>=6 and
           g["mechanism"]["wins"]-max(g[k]["wins"] for k in ("incumbent","alternate","basic"))>=.015*g["mechanism"]["tapes"]
           for g in held.values())
    r=dict(meta=meta,hashes=hashes,counts=counts,supported=enough,held=held,
           branches=2*c.TAPES*sum(map(len,labels.values())),diagnostic_pass=ok)
    c.save(a.output,r)
    print(json.dumps(r),flush=True)


if __name__=="__main__":
    main()
