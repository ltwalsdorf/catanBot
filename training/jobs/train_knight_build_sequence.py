"""Fit post-roll Knight/build ordering from matched legal continuations."""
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

BAND=35747000
BOARDS=60
CAP={"fit":24,"hold":16}
ARMS=("incumbent","alternate","paired_plan")
FEATS=("turn","score","leader","hand","anchor_knight","road","city","settlement",
       "road_length","road_rival","road_delta","road_target_gap","next_army_gap","knight_stock",
       "joint_near_awards","score_gap")
BUILD={"city","settlement","road"}


def menu(bot,v,a,i):
    p=v.seat
    knight=Action("knight")
    if (v.phase!="main" or v.offer is not None or v.turn<12 or v.scores[p]>=9
            or max(v.scores)>=10 or knight not in v.actions or a.kind not in BUILD|{"knight"}):
        return None
    if a==knight:
        builds=[b for b in v.actions if b.kind in BUILD]
        if not builds:
            return None
        build=max(builds,key=lambda b:(bot.score(v,b),b.kind,b.args))
    else:
        build=a
    if max(bot.score(v,k) for k in (knight,build))>=100:
        return None
    q=knight if a==build else build
    lengths=[longest_road(v.buildings,v.roads,s) for s in range(4)]
    rival=max(l for s,l in enumerate(lengths) if s!=p)
    target=max(5,rival+1)
    next_army=max(3,1+max(k for s,k in enumerate(v.knights_played) if s!=p))-v.knights_played[p]-1
    new_length=lengths[p]
    if build.kind=="road":
        roads=list(v.roads)
        roads[build.args[0]]=p
        new_length=longest_road(v.buildings,roads,p)
    near=(build.kind=="road" and v.road_award!=p and v.army_award!=p and
          new_length>lengths[p] and new_length>=target-1 and 0<=next_army<=1)
    seq=[(k.kind,k.args) for k in (a,q)]
    x=[v.turn/100,v.scores[p]/10,max(v.scores)/10,sum(v.hand)/12,int(a==knight),
       *(int(build.kind==k) for k in ("road","city","settlement")),
       lengths[p]/10,rival/10,(new_length-lengths[p])/5,(target-new_length)/6,
       next_army/4,sum(k=="knight" for k,_ in v.development)/4,int(near),
       (bot.score(v,q)-bot.score(v,a))/20]
    return dict(step=i,turn=v.turn,seat=p,group="knight-first" if a==knight else "build-first",
                near=near,moves=seq,x=x)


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
            for k in ("knight-first","build-first"):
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


def branch(sim,memo,start,follow,key,m):
    s=deepcopy(sim,dict(memo))
    g=s.game
    g.dice=c.dice(key^0x1E82B514)
    c.sampled_future(g,key^0xB7DC512)
    p=m["seat"]
    old=(g.road_award,g.army_award)
    s.advance(start)
    forced=0
    executed=0
    active=follow is not None
    award=[None,None]
    for _ in range(20000):
        for j,h in enumerate((g.road_award,g.army_award)):
            if h==p and old[j]!=p and award[j] is None:
                award[j]=g.turn
        if g.winner is not None:
            return dict(win=int(g.winner==p),turn=g.turn,executed=executed,forced=forced,award=award)
        b,v=s.decision()
        before=c.locked(b)
        a=b.choose(v)
        if active and (v.turn!=m["turn"] or (v.phase=="main" and v.seat==p and v.offer is None)):
            active=False
            if v.turn==m["turn"] and follow in v.actions and not before and not c.locked(b):
                forced=int(a!=follow)
                executed=1
                a=follow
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
    keys=[int(c.stable("knight-build-sequence-v1",r["job"],i,k)[:15],16) for k in range(c.TAPES)]
    memo=c.memory(s)
    return dict(row=r,menu=m,keys=keys,outcomes=[
        [branch(s,memo,a,None,key,m),branch(s,memo,alt,None,key,m),branch(s,memo,alt,a,key,m)] for key in keys])


def vector(m,j):
    return [int(j==1),int(j==2),*(x*int(j==1) for x in m["x"]),*(x*int(j==2) for x in m["x"])]


def fit(rows,weight):
    x=[]
    y=[]
    for r in rows:
        for j in (1,2):
            x.append(vector(r["menu"],j))
            turn=r["menu"]["turn"]
            value=lambda q:q["win"]+weight*sum(t is not None and t<=turn+4 for t in q["award"])
            y.append(np.mean([value(t[j])-value(t[0]) for t in r["outcomes"]]))
    x=np.array(x)
    scale=np.maximum(.08,np.sqrt(np.mean(x*x,axis=0)))
    x=x/scale
    w=np.linalg.solve(x.T@x/len(x)+.35*np.eye(x.shape[1]),x.T@np.array(y)/len(x))
    return dict(weight=weight,scale=scale.tolist(),coeff=w.tolist())


def selection(m,model):
    x=np.array([vector(m,j) for j in (1,2)])/model["scale"]
    v=x@model["coeff"]
    j=int(np.argmax(v))
    return j+1 if v[j]>=.035 else 0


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
            v["plans"]+=j==2
            for t in r["outcomes"]:
                q=t[j]
                v["tapes"]+=1
                v["wins"]+=q["win"]
                v["executed"]+=q["executed"]
                v["forced"]+=q["forced"]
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
                    models={k:fit(labels["fit"],w) for k,w in (("terminal",0.),("award",.12))}
                    path=a.output.with_suffix(".model.json")
                    c.save(path,models)
                    hashes["model"]=sha256(path.read_bytes()).hexdigest()
                    print("model frozen",hashes["model"],flush=True)
    held=measure(labels.get("hold",[]),models)
    ok=enough and all(g["award"]["forced"]>=8 and
           g["award"]["wins"]-max(g[k]["wins"] for k in ("incumbent","alternate","terminal"))>=.015*g["award"]["tapes"]
           for g in held.values())
    r=dict(meta=meta,hashes=hashes,counts=counts,supported=enough,held=held,
           branches=3*c.TAPES*sum(map(len,labels.values())),diagnostic_pass=ok)
    c.save(a.output,r)
    print(json.dumps(r),flush=True)


if __name__=="__main__":
    main()
