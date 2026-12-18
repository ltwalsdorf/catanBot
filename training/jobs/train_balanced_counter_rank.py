"""Fit balanced two-for-two counters from real incoming one-for-one offers."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from collect_future_world_teacher import sampled_future
from collect_public_afterstate_menus import stable
from collect_search_teacher import init
from diagnose_dice_variance import dice
from fit_dense_value import CONTROL,PIN
from planning_premium_reply import projects,value
from planning_trade_defense import active_seat
from planning_v2 import production
from resource_tracker import change
from simulator import Action,Offer,bundle,covers
from train_coverage_first_rank import source,write_raw
from train_distinct_turn_plans import memory
from train_expert_disagreement import locked
from train_planning_v2 import save

ARMS=("incumbent","neutral","balanced")
BASE=("turn","own_score","maker_score","maker_hand","substitute_supply","original_supply","maker_substitute_production",
      "maker_original_production","own_neutral_value","own_balanced_value","neutral_afford","balanced_afford",
      "neutral_risk","balanced_risk","extra_supply","maker_extra_production","own_extra_production","own_extra_count","accept_anchor","reject_anchor","counter_anchor")
TAPES=4
CAP={"fit":16,"hold":12}
RIDGE=.35
MARGIN=.035


def menu(bot,v,a,step):
    o=v.offer
    if (v.phase!="main" or o is None or o.target!=v.seat or o.maker!=active_seat(v)
        or a.kind not in ("accept","reject","counter") or Action("counter") not in v.actions
        or sum(o.give)!=1 or sum(o.take)!=1 or max(v.scores)>=9 or v.turn<8
        or v.hand_sizes[o.maker]<2 or not covers(v.hand,o.take)):
        return None
    p,q=v.seat,o.maker
    original=o.give.index(1)
    good=o.take.index(1)
    mine=projects(v,p)
    economy=production(v.board,v.buildings,v.robber)[q]
    baseline=value(v.hand,mine)
    ranked=[]
    for j in range(5):
        if j in (original,good):
            continue
        n=bundle([j])
        c=Action("counter",(q,o.take,n))
        pn=bot.tracker.afford_probability(q,n)
        vn=value(change(v.hand,o.take,n),mine)-baseline
        _,rn=bot.rival_terms(v,q,o.take,n,known=True)
        if c==a or pn<.28 or vn<-.10 or rn>.15:
            continue
        own_econ=production(v.board,v.buildings,v.robber)[p]
        for k in range(5):
            if k in (good,original,j) or v.hand[k]<2:
                continue
            give=bundle([good,k])
            take=bundle([original,j])
            d=Action("counter",(q,give,take))
            if a==d or not covers(v.hand,give):
                continue
            pb=bot.tracker.afford_probability(q,take)
            vb=value(change(v.hand,give,take),mine)-baseline
            _,rb=bot.rival_terms(v,q,give,take,known=True)
            if pb<.12 or vb<-.10 or rb>.15:
                continue
            ranked.append((vn+vb+.5*pn+.4*pb-rn-rb,-(5*j+k),c,d,
                [v.turn/100,v.scores[p]/10,v.scores[q]/10,v.hand_sizes[q]/12,
                 v.bank[j]/19,v.bank[original]/19,economy[j],economy[original],vn,vb,pn,pb,rn,rb,
                 v.bank[k]/19,economy[k],own_econ[k],v.hand[k]/8,
                 *(int(a.kind==t) for t in ("accept","reject","counter"))]))
    if not ranked:
        return None
    _,__,c,d,x=max(ranked,key=lambda z:z[:2])
    return dict(step=step,turn=v.turn,maker=q,seat=p,offer=[o.maker,o.target,list(o.give),list(o.take)],
                moves=[[z.kind,z.args] for z in (a,c,d)],x=x,group=a.kind)


def census(job):
    sim=source(*job)
    slots={}
    broad=Counter()
    for i in range(20000):
        if sim.game.winner is not None:
            return dict(job=job,slots=slots,broad=dict(broad))
        b,v=sim.decision()
        guard=locked(b)
        a=b.choose(v)
        if v.seat==job[2] and not guard and not locked(b):
            o=v.offer
            if v.phase=="main" and o is not None and o.target==v.seat and Action("counter") in v.actions:
                broad["incoming"]+=1
                if sum(o.give)==sum(o.take)==1:
                    broad["one_for_one"]+=1
            m=menu(b,v,a,i)
            if m:
                k=m["group"]
                broad[k]+=1
                t=stable(job,i,k)
                if k not in slots or t<slots[k]["token"]:
                    slots[k]=dict(step=i,digest=stable(m),token=t)
        sim.advance(a)
    raise RuntimeError("Unfinished source")


def plan(rows,cap):
    out={}
    used=set()
    for strict in (False,True):
        for _ in range(cap):
            for action in ("counter","reject","accept"):
                k=f"{strict}:{action}"
                selected=out.setdefault(k,[])
                pool=[r for r in rows if r["job"][3]==strict and action in r["slots"] and tuple(r["job"]) not in used]
                if pool:
                    r=min(pool,key=lambda r:(sum(x["job"][0]==r["job"][0] for x in selected),
                                  sum(x["job"][2]==r["job"][2] for x in selected),r["slots"][action]["token"]))
                    selected.append(dict(job=r["job"],group=action,**r["slots"][action]))
                    used.add(tuple(r["job"]))
    return out


def replay(r):
    s=source(*r["job"])
    for i in range(r["step"]+1):
        b,v=s.decision()
        before=locked(b)
        a=b.choose(v)
        if i<r["step"]:
            s.advance(a)
    m=menu(b,v,a,i)
    if before or locked(b) or v.seat!=r["job"][2] or not m or stable(m)!=r["digest"]:
        raise ValueError("Frozen legal offer menu failed replay")
    return s,m


def freeze(x):
    return tuple(map(freeze,x)) if isinstance(x,(tuple,list)) else x


def branch(sim,memo,move,key,m):
    s=deepcopy(sim,dict(memo))
    game=s.game
    game.dice=dice(key ^ 0x83157AF91)
    sampled_future(game,key ^ 0x6B2A8801F)
    p,q=m["seat"],m["maker"]
    original=Offer(*freeze(m["offer"]))
    exact=Offer(p,*move.args) if move.kind=="counter" else original if move.kind=="accept" else None
    confirmation=None
    reply=None
    quoted=(move.kind=="counter")
    offset=len(game.events)
    s.advance(move)
    # Track the very first reply to the exact offer, not a later renegotiated quote.
    for i in range(40):
        if game.offer is None or game.winner is not None:
            break
        b,v=s.decision()
        a=b.choose(v)
        if exact is not None and game.offer==exact and not game.accepted and reply is None:
            reply=a.kind
        s.advance(a)
    else:
        raise RuntimeError("Unclosed negotiation")
    for e in game.events[offset:]:
        if e.kind=="trade" and p in (e.data[0].maker,e.data[0].target):
            confirmation=e.data[0]
            break
    if move.kind=="accept":
        reply="accept"
    if move.kind=="reject":
        reply="reject"
    closed=confirmation is not None
    match=confirmation is not None and confirmation==exact
    net=0
    if closed:
        net=(sum(confirmation.take)-sum(confirmation.give))*(1 if confirmation.maker==p else -1)
    maker_points=0
    focal_points=0
    first_focal_turn=None
    for _ in range(20000):
        if game.winner is not None:
            return dict(win=int(game.winner==p),turn=game.turn,quoted=quoted,reply=reply,
                        any_trade=closed,exact_trade=match,net=net,maker_points=maker_points,focal_points=focal_points)
        b,v=s.decision()
        a=b.choose(v)
        if v.seat==p and active_seat(v)==p and v.turn>m["turn"] and v.phase=="main" and first_focal_turn is None:
            first_focal_turn=v.turn
        if a.kind in ("city","settlement"):
            maker_points+=int(v.turn==m["turn"] and v.seat==q)
            focal_points+=int(first_focal_turn is not None and v.turn==first_focal_turn and v.seat==p)
        s.advance(a)
    raise RuntimeError("Incomplete trade continuation")


def label(r):
    s,m=replay(r)
    memo=memory(s)
    moves=[Action(k,freeze(args)) for k,args in m["moves"]]
    for a in moves:
        s.game.validate(a)
    keys=[int(stable("balanced-counter-v1",r["job"],r["step"],i)[:15],16) for i in range(TAPES)]
    return dict(row=r,menu=m,keys=keys,outcomes=[[branch(s,memo,a,k,m) for a in moves] for k in keys])


def x(m,i):
    return [int(i==1),int(i==2),*(v*int(i==1) for v in m["x"]),*(v*int(i==2) for v in m["x"])]


def fit(rows,point_weight):
    entries=[]
    strata=Counter((r["row"]["job"][3],r["row"]["group"]) for r in rows)
    for r in rows:
        weight=1/strata[(r["row"]["job"][3],r["row"]["group"])]
        for j in (1,2):
            target=[]
            for o in r["outcomes"]:
                a,b=o[0],o[j]
                target.append(b["win"]-a["win"]+point_weight*((b["focal_points"]-b["maker_points"])-(a["focal_points"]-a["maker_points"])))
            entries.append((x(r["menu"],j),np.mean(target),weight))
    z=np.array([a for a,_,_ in entries])
    y=np.array([b for _,b,_ in entries])
    w=np.array([c for _,_,c in entries])
    w=w/w.sum()
    scale=np.maximum(.08,np.sqrt(np.average(z*z,axis=0,weights=w)))
    z=z/scale
    coeff=np.linalg.solve((z*w[:,None]).T@z+RIDGE*np.eye(z.shape[1]),z.T@(w*y))
    return dict(point_weight=point_weight,scale=scale.tolist(),coeff=coeff.tolist())


def select(m,model):
    values=(np.array([x(m,i) for i in (1,2)])/model["scale"])@np.array(model["coeff"])
    j=int(np.argmax(values))
    return j+1 if values[j]>=MARGIN else 0


def metrics(rows,models):
    o={}
    for r in rows:
        tag=str(r["row"]["job"][3]).lower()
        g=o.setdefault(tag,{k:Counter() for k in (*ARMS,*models)})
        votes={k:select(r["menu"],m) for k,m in models.items()}
        for k,i in (dict(zip(ARMS,range(3),strict=True))|votes).items():
            z=g[k]
            z["menus"]+=1
            z["edits"]+=i!=0
            z["menus_exact_closed"]+=any(out[i]["exact_trade"] for out in r["outcomes"])
            for out in r["outcomes"]:
                q=out[i]
                z["tapes"]+=1
                z["wins"]+=q["win"]
                z["net"]+=q["net"]
                z["maker_points"]+=q["maker_points"]
                z["focal_points"]+=q["focal_points"]
                z["quoted"]+=q["quoted"]
                z["any_trade"]+=q["any_trade"]
                z["exact_trade"]+=q["exact_trade"]
                z["reply:"+str(q["reply"])]+=1
    return {k:{n:dict(s) for n,s in v.items()} for k,v in o.items()}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=35547000)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    champ=(docs/cat[CONTROL]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=PIN:
        raise ValueError("Wrong incumbent")
    jobs={k:[(a.seed+o+i,i%6,s,t) for i in range(42) for s in range(4) for t in (False,True)]
          for k,o in (("fit",0),("hold",2000))}
    meta=dict(seed=a.seed,base=check_output(["git","rev-parse","HEAD"],text=True).strip(),champion=PIN,
              graph=sha256(graph).hexdigest(),source=sha256(Path(__file__).read_bytes()).hexdigest(),
              simulator=sha256(Path("simulator.py").read_bytes()).hexdigest(),features=BASE,plan=stable(jobs),
              tapes=TAPES,ridge=RIDGE,margin=MARGIN)
    hashes={}
    plans={}
    censuses={}
    labeled={}
    models={}
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for k,items in jobs.items():
            censuses[k]=[]
            for i,r in enumerate(pool.map(census,items,chunksize=2),1):
                censuses[k].append(r)
                if i%48==0:
                    print(k,"census",i,len(items),flush=True)
            plans[k]=plan(censuses[k],CAP[k])
        for k,v in (("census",censuses),("plan",plans)):
            hashes[k]=write_raw(a.output.with_suffix(f".{k}.json.gz"),v)
        counts={k:{z:len(v) for z,v in groups.items()} for k,groups in plans.items()}
        enough=all(sum(n for j,n in group.items() if j.startswith(str(s)))>=8
                   for group in counts.values() for s in (False,True))
        print("frozen support",counts,enough,flush=True)
        if enough:
            for k in ("fit","hold"):
                labeled[k]=[]
                rows=[r for group in plans[k].values() for r in group]
                for i,r in enumerate(pool.map(label,rows),1):
                    labeled[k].append(r)
                    if i%16==0:
                        print(k,"labels",i,len(rows),flush=True)
                hashes[k]=write_raw(a.output.with_suffix(f".{k}.json.gz"),labeled[k])
                if k=="fit":
                    models={n:fit(labeled[k],w) for n,w in (("terminal",0.),("tempo",.12))}
                    path=a.output.with_suffix(".model.json")
                    save(path,models)
                    hashes["model"]=sha256(path.read_bytes()).hexdigest()
                    print("model frozen",hashes["model"],flush=True)
    held=metrics(labeled.get("hold",[]),models)
    q=dict(meta=meta,hashes=hashes,counts=counts,supported=enough,held=held,
           branches=3*TAPES*sum(len(v) for v in labeled.values()),
           diagnostic_pass=enough and all(g["tempo"]["edits"]>=5 and
               g["tempo"]["wins"]>max(g["terminal"]["wins"],g["incumbent"]["wins"]) for g in held.values()))
    save(a.output,q)
    print(json.dumps(q),flush=True)


if __name__=="__main__":
    main()
