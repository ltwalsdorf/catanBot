"""Learn legal paid city, settlement, or immediate point-bridge alternatives."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from board import INCIDENT
from collect_public_afterstate_menus import stable,state,STATE
from collect_search_teacher import init
from fit_dense_value import CONTROL,PIN
from planning_certified_finish import initial,steps,score
from planning_snake import board_features
from simulator import Action
from train_coverage_first_rank import source,write_raw
from train_distinct_turn_plans import memory
from train_expert_disagreement import branch,locked
from train_planning_v2 import save
from train_project_menu_rank import pay

POINT=("city","settlement")
KINDS=(*POINT,"road","bank")
CONTEXT=("turn","own_points","rival_points","settlement_risk")
FEATURES=("score_gap",*KINDS,"contested","new_production_types","future_points","best_follow_pips",
          *("delta_"+k for k in STATE),*(k+"_"+p for k in CONTEXT for p in KINDS))
TAPES=4
MARGIN=.035
RIDGE=.35
CAP=14


def site_value(v,a,profiles):
    i=a.args[0]
    pips,_,ports=profiles[i]
    crossed=sum(v.roads[e] is not None and v.roads[e]!=v.seat for e in INCIDENT[i])
    return (int(a.kind=="settlement" and crossed>0),sum(pips),len(ports),-i)


def follow(v,node,profiles):
    points=[a for a in steps(node,v.seat,v.board,bank=False) if a.kind in POINT]
    if not points:
        return 0,0
    return len({a.kind for a in points}),max(site_value(v,a,profiles)[1] for a in points)


def make_menu(bot,v,a):
    if (v.phase!="main" or v.offer is not None or a.kind not in KINDS
        or not 3<=v.scores[v.seat]<=7 or max(v.scores)>=9):
        return None
    offers=[b for b in v.actions if b.kind in POINT]
    if not offers:
        return None
    anchor_score=bot.score(v,a)
    if anchor_score>=100:
        return None
    profiles=board_features(v.board)
    root=initial(v)
    base=state(v,root)
    candidate=[a]
    for kind in POINT:
        if a.kind==kind:
            continue
        group=[b for b in offers if b.kind==kind]
        if group:
            candidate.append(max(group,key=lambda b:site_value(v,b,profiles)))
    # A bridge must enable a point on this turn without guessing a roll or a deal.
    bridges=[]
    for b in v.actions:
        if b.kind not in ("bank","road") or b==a:
            continue
        node=pay(v,root,b)
        count,pips=follow(v,node,profiles)
        if count:
            bridges.append(((count,pips,sum(node.hand),b.kind,b.args),b))
    if bridges and a.kind in POINT:
        candidate.append(max(bridges,key=lambda z:z[0])[1])
    if len(candidate)<2:
        return None
    rows=[]
    rival=max(s for p,s in enumerate(v.scores) if v.seat!=p)
    risk=max((site_value(v,b,profiles)[0] for b in offers),default=0)
    ctx=(v.turn/100,v.scores[v.seat]/10,rival/10,risk)
    for b in candidate:
        node=pay(v,root,b)
        s=bot.score(v,b)
        if s>=100 or score(node,v.seat)>=9:
            return None
        after=state(v,node)
        following=follow(v,node,profiles)
        types=[int(b.kind==k) for k in KINDS]
        d=[y-x for x,y in zip(base,after,strict=True)]
        rows.append(dict(move=[b.kind,list(b.args)],x=[(s-anchor_score)/10,*types,
                    site_value(v,b,profiles)[0] if b.kind in POINT else 0,
                    sum(x==0 and y>0 for x,y in zip(base[7:12],after[7:12],strict=True)),
                    *following,*d,*(f*t for f in ctx for t in types)]))
    group="dual" if {b.kind for b in offers}==set(POINT) else "bridge"
    return dict(group=group,actions=rows,turn=v.turn)


def census(job):
    sim=source(*job)
    picks={}
    seed,order,seat,strict=job
    for i in range(20000):
        if sim.game.winner is not None:
            return dict(seed=seed,order=order,seat=seat,strict=strict,menus=picks)
        b,v=sim.decision()
        guard=locked(b)
        a=b.choose(v)
        if v.seat==seat and not guard and not locked(b):
            m=make_menu(b,v,a)
            if m:
                group=m["group"]
                token=stable(job,i)
                if group not in picks or token<picks[group]["token"]:
                    picks[group]=dict(step=i,digest=stable(m),token=token)
        sim.advance(a)
    raise RuntimeError("Unfinished source")


def plan(rows):
    used=set()
    result=[]
    for strict in (False,True):
        selected={g:[] for g in ("dual","bridge")}
        for _ in range(CAP):
            for g in selected:
                pool=[r for r in rows if r["strict"]==strict and g in r["menus"]
                      and (r["seed"],r["seat"],strict) not in used]
                if not pool:
                    continue
                prior=selected[g]
                r=min(pool,key=lambda r:(sum(x["seed"]==r["seed"] for x in prior),
                                         sum(x["seat"]==r["seat"] for x in prior),
                                         r["menus"][g]["token"]))
                chosen={k:r[k] for k in ("seed","order","seat","strict")}|r["menus"][g]|{"group":g}
                prior.append(chosen)
                result.append(chosen)
                used.add((r["seed"],r["seat"],strict))
    return result


def replay(row):
    s=source(*(row[x] for x in ("seed","order","seat","strict")))
    for i in range(row["step"]+1):
        b,v=s.decision()
        guard=locked(b)
        a=b.choose(v)
        if i<row["step"]:
            s.advance(a)
    m=make_menu(b,v,a)
    if guard or locked(b) or not m or stable(m)!=row["digest"] or m["group"]!=row["group"]:
        raise ValueError("Exact menu replay mismatch")
    return s,m


def choices(menu,models):
    x=np.array([r["x"] for r in menu["actions"]])
    out={}
    for k,m in models.items():
        q=((x[1:]-x[0])[:,:len(m["scale"])]/m["scale"])@np.array(m["weights"])
        j=int(np.argmax(q))
        out[k]=j+1 if q[j]>=MARGIN else 0
    return out


def simulate_row(task):
    r,models=task
    sim,m=replay(r)
    actions=[Action(k,tuple(v)) for k,v in (x["move"] for x in m["actions"])]
    for a in actions:
        sim.game.validate(a)
    memo=memory(sim)
    p=choices(m,models) if models else {}
    idx=sorted({0,*p.values()}) if models else list(range(len(actions)))
    rng=[int(stable("dual-point-v1",r["digest"],r["seed"],r["seat"],r["strict"],i)[:15],16)
         for i in range(TAPES)]
    return dict(row=r,menu=m,choices=p,indices=idx,keys=rng,
                outcomes=[[branch(sim,memo,actions[j],k,r["seat"]) for j in idx] for k in rng])


def fit(rows,context):
    width=len(FEATURES) if context else 5
    xs,ys,ws=[],[],[]
    groups=Counter((r["row"]["strict"],r["row"]["group"]) for r in rows)
    for r in rows:
        x=np.array([z["x"] for z in r["menu"]["actions"]])
        y=np.array(r["outcomes"])[:,:,0]
        xs.extend((x[1:]-x[0])[:,:width])
        ys.extend((y[:,1:]-y[:,:1]).mean(axis=0))
        ws.extend([1/((len(x)-1)*groups[r["row"]["strict"],r["row"]["group"]])]*(len(x)-1))
    x,y,w=map(np.asarray,(xs,ys,ws))
    scale=np.maximum(.08,np.sqrt(np.average(x*x,axis=0,weights=w)))
    z=x/scale
    w=w/w.sum()
    param=np.linalg.solve((z*w[:,None]).T@z+RIDGE*np.eye(z.shape[1]),z.T@(w*y))
    return dict(context=context,scale=scale.tolist(),weights=param.tolist())


def metrics(rows,models):
    out={}
    for r in rows:
        n=("strict" if r["row"]["strict"] else "ordinary")+":"+r["row"]["group"]
        g=out.setdefault(n,{"n":0,"incumbent":0,**{k:0 for k in models},**{k+"_edits":0 for k in models}})
        w=np.array(r["outcomes"])[:,:,0]
        g["n"]+=len(w)
        g["incumbent"]+=int(w[:,0].sum())
        for k,j in r["choices"].items():
            g[k]+=int(w[:,r["indices"].index(j)].sum())
            g[k+"_edits"]+=int(j!=0)
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=35047000)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    docs=Path("docs")
    cat={x["id"]:x for x in json.loads((docs/"bots.json").read_text())}
    champ=(docs/cat[CONTROL]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=PIN:
        raise ValueError("Wrong incumbent")
    jobs={k:[(a.seed+o+i,i%6,s,t) for i in range(36) for s in range(4) for t in (False,True)]
          for k,o in (("fit",0),("hold",2000))}
    provenance=dict(seed=a.seed,champion=PIN,graph=sha256(graph).hexdigest(),
        simulator=sha256(Path("simulator.py").read_bytes()).hexdigest(),source=sha256(Path(__file__).read_bytes()).hexdigest(),
        base=check_output(["git","rev-parse","HEAD"],text=True).strip(),features=FEATURES,tapes=TAPES,cap=CAP,
        margin=MARGIN,ridge=RIDGE,census_plan=stable(jobs))
    raw={}
    plans={}
    labels={}
    models={}
    hashes={}
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for k,part in jobs.items():
            raw[k]=[]
            for i,r in enumerate(pool.map(census,part),1):
                raw[k].append(r)
                if i%48==0:
                    print(k,"census",i,len(part),flush=True)
            plans[k]=plan(raw[k])
        for k,v in (("census",raw),("plan",plans)):
            hashes[k]=write_raw(a.output.with_suffix(f".{k}.json.gz"),v)
        counts={k:{q:sum(r["strict"]==s and g in r["menus"] for r in raw[k])
                   for q,s,g in ((f"{strict}:{group}",strict,group) for strict in (False,True)
                                 for group in ("dual","bridge"))} for k in raw}
        supported=all(n>=8 for group in counts.values() for n in group.values())
        realized={k:{q:sum(str(r["strict"])+":"+r["group"]==q for r in plans[k])
                     for q in counts[k]} for k in raw}
        supported=supported and all(n>=8 for group in realized.values() for n in group.values())
        print("frozen support",counts,realized,supported,flush=True)
        if supported:
            for k in ("fit","hold"):
                labels[k]=list(pool.map(simulate_row,[(r,models) for r in plans[k]]))
                hashes[k]=write_raw(a.output.with_suffix(f".{k}.json.gz"),labels[k])
                if k=="fit":
                    models={n:fit(labels[k],c) for n,c in (("compact",False),("context",True))}
                    path=a.output.with_suffix(".model.json")
                    save(path,models)
                    hashes["model"]=sha256(path.read_bytes()).hexdigest()
                    print("fit frozen",hashes["model"],flush=True)
    held=metrics(labels.get("hold",[]),models)
    branches=sum(len(t) for group in labels.values() for r in group for t in r["outcomes"])
    passed=supported and all(g["context_edits"]>=4 and g["context"]>g["incumbent"] and
                            g["context"]>=g["compact"] for g in held.values())
    q=dict(meta=provenance,hashes=hashes,counts=counts,realized=realized,
           support=supported,branches=branches,held=held,diagnostic_pass=passed)
    save(a.output,q)
    print(json.dumps(q),flush=True)


if __name__=="__main__":
    main()
