"""Learn when a paid road's new settlement sites survive real opponent turns."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from board import INCIDENT, NEIGHBORS
from collect_future_world_teacher import sampled_future
from collect_public_afterstate_menus import stable,state,STATE
from collect_search_teacher import init
from diagnose_dice_variance import dice
from fit_dense_value import CONTROL,PIN
from planning_certified_finish import initial,score
from planning_economy_beam import access
from planning_snake import board_features
from simulator import Action
from train_coverage_first_rank import source,write_raw
from train_distinct_turn_plans import memory
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_project_menu_rank import pay

OTHER=("bank","buy","end")
FEATURES=("prior","road_is_anchor","new_sites","best_pips","resource_diversity","port_sites",
          "rival_direct_access","rival_near_access","cards_after_road","turn","own_points","rival_points",
          *(f"delta_{k}" for k in STATE))
TAPES=4
CAP={"fit":12,"hold":8}
RIDGE=.30
MARGIN=.035


def threatened(v,spot,near=False):
    sites=(spot,*NEIGHBORS[spot]) if near else (spot,)
    return len({v.roads[e] for i in sites for e in INCIDENT[i]
                if v.roads[e] is not None and v.roads[e]!=v.seat})


def menu(bot,v,a,step):
    if (v.phase!="main" or v.offer is not None or a.kind not in ("road",*OTHER)
        or not 3<=v.scores[v.seat]<=7 or max(v.scores)>=9):
        return None
    if bot.score(v,a)>=100:
        return None
    root=initial(v)
    earlier=set(access(v.buildings,v.roads,v.seat))
    profiles=board_features(v.board)
    roads=[]
    for b in v.actions:
        if b.kind!="road" or (a.kind=="road" and b!=a):
            continue
        q=pay(v,root,b)
        sites=sorted(set(access(q.buildings,q.roads,v.seat))-earlier)
        if sites:
            roads.append((b,q,sites))
    if not roads:
        return None
    road,r,sites=max(roads,key=lambda z:(max(sum(profiles[i][0]) for i in z[2]),len(z[2]),z[0].args))
    if a.kind=="road":
        alt=[b for b in v.actions if b.kind in OTHER]
        if not alt:
            return None
        other=max(alt,key=lambda b:(bot.score(v,b),b.kind,b.args))
    else:
        other=a
    prior_r,prior_o=bot.score(v,road),bot.score(v,other)
    if max(prior_r,prior_o)>=100:
        return None
    node=root if other.kind=="end" else pay(v,root,other)
    if max(score(r,v.seat),score(node,v.seat))>=9:
        return None
    before=state(v,root)
    delta=[x-y for x,y in zip(state(v,r),state(v,node),strict=True)]
    vec=[(prior_r-prior_o)/10,int(a==road),len(sites),max(sum(profiles[i][0]) for i in sites)/15,
         max(sum(x==0 and y>0 for x,y in zip(before[7:12],profiles[i][0],strict=True)) for i in sites),
         sum(bool(profiles[i][2]) for i in sites),
         sum(threatened(v,i) for i in sites),sum(threatened(v,i,True) for i in sites),
         sum(r.hand),v.turn/100,v.scores[v.seat]/10,max(v.scores)/10,*delta]
    return dict(step=step,turn=v.turn,road=[road.kind,list(road.args)],other=[other.kind,list(other.args)],
                anchor=int(a==road),sites=sites,x=vec,stratum=other.kind)


def census(job):
    sim=source(*job)
    chosen={}
    for i in range(20000):
        if sim.game.winner is not None:
            return dict(job=job,slots=chosen)
        b,v=sim.decision()
        guard=locked(b)
        a=b.choose(v)
        if v.seat==job[2] and not guard and not locked(b):
            z=menu(b,v,a,i)
            if z:
                k=z["stratum"]
                key=stable(job,k,i)
                if k not in chosen or key<chosen[k]["token"]:
                    chosen[k]=dict(step=i,token=key,digest=stable(z))
        sim.advance(a)
    raise RuntimeError("Unfinished source")


def plan(rows,cap):
    groups={}
    used=set()
    for strict in (False,True):
        pools={k:[r for r in rows if r["job"][3]==strict and k in r["slots"]] for k in OTHER}
        order=sorted(pools,key=lambda k:(len(pools[k]),k))
        for _ in range(cap):
            for k in order:
                taken=groups.setdefault(f"{strict}:{k}",[])
                can=[r for r in pools[k] if tuple(r["job"]) not in used]
                if not can:
                    continue
                r=min(can,key=lambda r:(sum(r["job"][0]==x["job"][0] for x in taken),
                                        sum(r["job"][2]==x["job"][2] for x in taken),r["slots"][k]["token"]))
                taken.append(dict(job=r["job"],group=k,**r["slots"][k]))
                used.add(tuple(r["job"]))
    return groups


def replay(r):
    s=source(*r["job"])
    for i in range(r["step"]+1):
        b,v=s.decision()
        guard=locked(b)
        a=b.choose(v)
        if i<r["step"]:
            s.advance(a)
    m=menu(b,v,a,i)
    if v.seat!=r["job"][2] or guard or locked(b) or not m or stable(m)!=r["digest"]:
        raise ValueError("Frozen menu mismatch")
    return s,m


def rival_blocks(buildings,sites,seat):
    return sum(any(buildings[j] is not None and buildings[j][0]!=seat
                   for j in (i,*NEIGHBORS[i])) for i in sites)


def rollout(s,memo,action,key,seat,m):
    s=deepcopy(s,dict(memo))
    s.game.dice=dice(key ^ 0x83157AF91)
    sampled_future(s.game,key ^ 0x6B2A8801F)
    s.game.validate(action)
    s.advance(action)
    sites=set(m["sites"])
    realized=False
    blocked,reachable,funded=None,None,None
    for _ in range(20000):
        if s.game.winner is not None:
            return dict(win=int(s.game.winner==seat),end=s.game.turn,blocked=blocked,reachable=reachable,
                        funded=funded,built=realized)
        b,v=s.decision()
        if (v.seat==seat and v.turn>m["turn"] and blocked is None and v.phase=="roll"):
            blocked=rival_blocks(v.buildings,sites,seat)
        if v.seat==seat and v.turn>m["turn"] and reachable is None and v.phase=="main" and v.offer is None:
            reachable=len(sites.intersection(access(v.buildings,v.roads,seat)))
            funded=sum(a.kind=="settlement" and a.args[0] in sites for a in v.actions)
        a=b.choose(v)
        if v.seat==seat and v.turn<=m["turn"]+4 and a.kind=="settlement" and a.args[0] in sites:
            realized=True
        s.advance(a)
    raise RuntimeError("Unfinished outcome")


def label(r):
    s,m=replay(r)
    keys=[int(stable("frontier-realization-v1",r["job"],r["step"],j)[:15],16) for j in range(TAPES)]
    options=[Action(k,tuple(x)) for k,x in (m["other"],m["road"])]
    memo=memory(s)
    return dict(row=r,menu=m,keys=keys,outcomes=[[rollout(s,memo,z,key,r["job"][2],m) for z in options] for key in keys])


def target(x):
    return float(x["built"] or bool(x["funded"]))


def fit(rows,auxiliary):
    x=np.array([r["menu"]["x"] for r in rows])
    y=np.array([[(b["win"]-a["win"])*(1-auxiliary)+(target(b)-target(a))*auxiliary
                 for a,b in r["outcomes"]] for r in rows]).mean(axis=1)
    population=Counter((r["row"]["job"][3],r["row"]["group"]) for r in rows)
    w=np.array([1/population[r["row"]["job"][3],r["row"]["group"]] for r in rows])
    w=w/w.sum()
    scale=np.maximum(.08,np.sqrt(np.average(x*x,axis=0,weights=w)))
    z=x/scale
    coef=np.linalg.solve((z*w[:,None]).T@z+RIDGE*np.eye(z.shape[1]),z.T@(w*y))
    return dict(auxiliary=auxiliary,scale=scale.tolist(),coef=coef.tolist())


def select(row,model):
    a=row["anchor"]
    advantage=(np.array(row["x"])/model["scale"])@np.array(model["coef"])
    return 1-a if (1-2*a)*advantage>=MARGIN else a


def summarize(rows,models):
    groups={}
    for z in rows:
        key=str(z["row"]["job"][3]).lower()
        m=z["menu"]
        s=groups.setdefault(key,dict(menus=0,all_road_wins=0,all_other_wins=0,blocked_road=0,blocked_other=0,
            road_funded_or_built=0,other_funded_or_built=0,tapes=0,observed_road_roll=0,observed_other_roll=0,
            **{k:dict(wins=0,funded_or_built=0,edits=0) for k in ("incumbent",*models)}))
        s["menus"]+=1
        s["tapes"]+=len(z["keys"])
        p={k:select(m,v) for k,v in models.items()}
        for k,j in dict(incumbent=m["anchor"],**p).items():
            s[k]["edits"]+=int(j!=m["anchor"])
            s[k]["wins"]+=sum(pair[j]["win"] for pair in z["outcomes"])
            s[k]["funded_or_built"]+=int(sum(target(pair[j]) for pair in z["outcomes"]))
        for a,b in z["outcomes"]:
            s["all_other_wins"]+=a["win"]
            s["all_road_wins"]+=b["win"]
            for k,x in (("road",b),("other",a)):
                s["observed_"+k+"_roll"]+=int(x["blocked"] is not None)
                s["blocked_"+k]+=int(bool(x["blocked"]))
                s[k+"_funded_or_built"]+=int(target(x))
    return groups


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=35247000)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    docs=Path("docs")
    cat={z["id"]:z for z in json.loads((docs/"bots.json").read_text())}
    champ=(docs/cat[CONTROL]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=PIN:
        raise ValueError("Wrong incumbent")
    jobs={k:[(a.seed+o+i,i%6,s,b) for i in range(30) for s in range(4) for b in (False,True)]
          for k,o in (("fit",0),("hold",2000))}
    meta=dict(seed=a.seed,base=check_output(["git","rev-parse","HEAD"],text=True).strip(),champion=PIN,
        graph=sha256(graph).hexdigest(),source=sha256(Path(__file__).read_bytes()).hexdigest(),
        simulator=sha256(Path("simulator.py").read_bytes()).hexdigest(),plan_sha256=stable(jobs),
        features=FEATURES,tapes=TAPES,ridge=RIDGE,margin=MARGIN)
    hashes={}
    censuses={}
    plans={}
    models={}
    data={}
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for k,items in jobs.items():
            censuses[k]=[]
            for i,r in enumerate(pool.map(census,items),1):
                censuses[k].append(r)
                if i%48==0:
                    print(k,"census",i,len(items),flush=True)
            plans[k]=plan(censuses[k],CAP[k])
        for k,v in (("census",censuses),("plan",plans)):
            hashes[k]=write_raw(a.output.with_suffix(f".{k}.json.gz"),v)
        counts={k:{z:len(v) for z,v in part.items()} for k,part in plans.items()}
        supported=all(sum(v for z,v in part.items() if z.startswith(str(s)))>=12
                      for part in counts.values() for s in (False,True))
        print("frozen",counts,supported,flush=True)
        if supported:
            for k in ("fit","hold"):
                rows=[r for g in plans[k].values() for r in g]
                data[k]=[]
                for i,r in enumerate(pool.map(label,rows),1):
                    data[k].append(r)
                    if i%16==0:
                        print(k,"labels",i,len(rows),flush=True)
                hashes[k]=write_raw(a.output.with_suffix(f".{k}.json.gz"),data[k])
                if k=="fit":
                    models={n:fit(data[k],u) for n,u in (("terminal",0.),("joint",.30))}
                    m=a.output.with_suffix(".model.json")
                    save(m,models)
                    hashes["model"]=sha256(m.read_bytes()).hexdigest()
                    print("model frozen",hashes["model"],flush=True)
    held=summarize(data.get("hold",[]),models)
    branches=TAPES*2*sum(len(v) for v in data.values())
    ready=supported and all(g["joint"]["edits"]>=4 and g["joint"]["wins"]>max(g["terminal"]["wins"],g["incumbent"]["wins"])
                            for g in held.values())
    q=dict(meta=meta,hashes=hashes,counts=counts,held=held,branches=branches,supported=supported,diagnostic_pass=ready)
    save(a.output,q)
    print(json.dumps(q),flush=True)


if __name__=="__main__":
    main()
