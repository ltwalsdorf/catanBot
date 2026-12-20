"""Same-target, equal-cost maritime payments with a fixed next-turn project."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

import numpy as np
from simulator import Action,COSTS,bank_rate
from planning_certified_finish import advance,initial
from planning_economy_beam import access
from train_expert_disagreement import locked
from train_planning_v2 import save
import train_point_recipe_option as forecast
import train_coverage_first_rank as core
import train_graph_proposal_strata as framework

SEED=48747000
BOARDS=72
TAPES=8
KEYS=forecast.KEYS
FLOOR=8
CAP=12
MARGIN=.02
RIDGE=1.


def opportunity(v,root,a,recipe):
    after=advance(root,v.seat,v.board,a)
    payout=forecast.payout(v.board,after.buildings,after.bank,v.robber,v.seat)
    dist=[forecast.mass(after.hand,payout,{recipe},t)[2]/36**t for t in (1,2,3,4)]
    return after,dist


def capture(bot,v,a,i):
    if v.phase!="main" or a.kind!="bank" or max(v.scores)>=9 or not 3<=v.scores[v.seat]<=7:
        return None
    rated=bot.score(v,a)
    if rated>=100:
        return None
    seat=v.seat
    root=initial(v)
    allow=[]
    if (seat,1) in root.buildings and root.buildings.count((seat,2))<4:
        allow.append("city")
    if access(root.buildings,root.roads,seat):
        allow.append("settlement")
    if not allow:
        return None
    anchor=advance(root,seat,v.board,a)
    def deficit(n,k):
        return sum(max(0,y-x) for x,y in zip(n.hand,COSTS[k],strict=True))
    # Fix the project from the incumbent's post-exchange state first.
    recipe=min(allow,key=lambda k:(deficit(anchor,k),k!="city"))
    gap=deficit(anchor,recipe)
    if not 1<=gap<=2:
        return None
    pay,take=a.args
    rate=bank_rate(v.board.ports,v.buildings,seat,pay)
    options=[b for b in v.actions if b.kind=="bank" and b!=a and b.args[1]==take
             and bank_rate(v.board.ports,v.buildings,seat,b.args[0])==rate
             and rated-6<=bot.score(v,b)<100]
    if not options:
        return None
    _,old=opportunity(v,root,a,recipe)
    candidates=[]
    for b in options:
        z=advance(root,seat,v.board,b)
        if deficit(z,recipe)!=gap or any(deficit(z,k)==0 for k in allow):
            continue
        _,d=opportunity(v,root,b,recipe)
        candidates.append((sum(d),bot.score(v,b),b.args,d,b))
    if not candidates:
        return None
    _,s,_,new,b=max(candidates)
    delta=[y-x for x,y in zip(old,new,strict=True)]
    if sum(delta)<.10 or delta[-1]<0:
        return None
    features=[1.,float(recipe=="city"),gap/2,v.turn/60,v.scores[seat]/8,(s-rated)/6,
              *delta,float(rate)/4,old[-1],new[-1]]
    return dict(step=i,turn=v.turn,recipe=recipe,rate=rate,gap=gap,
                forecast=[old,new],x=features,actions=[list(a.args),list(b.args)])


def keys(fold):
    start=SEED+2000*(fold=="hold")
    return [(start+i,i%6,p,s) for i in range(BOARDS) for p in range(4) for s in (False,True)]


def trace(key):
    s=core.source(*key)
    for i in range(20000):
        if s.game.winner is not None:
            return None,None
        b,v=s.decision()
        prior=locked(b)
        a=b.choose(v)
        if v.seat==key[2] and not prior and not locked(b):
            p=capture(b,v,a,i)
            if p:
                return p,s
        s.advance(a)
    raise RuntimeError("Unfinished source")


def census(key):
    p,_=trace(key)
    return {**dict(zip(KEYS,key,strict=True)),"position":p}


def choose(rows):
    out=[]
    for strict in (False,True):
        by={}
        for r in rows:
            if r["strict"]==strict and r["position"]:
                by.setdefault(r["seed"],r)
        if len(by)<FLOOR:
            return []
        out.extend(list(by.values())[:CAP])
    return out


def label(r):
    p,s=trace(tuple(r[k] for k in KEYS))
    if p!=r["position"]:
        raise ValueError("Census prefix mismatch")
    ts=[r["seed"]*4096+r["seat"]*128+int(r["strict"])*64+i for i in range(TAPES)]
    return dict(row=r,tapes=ts,outcomes=[[forecast.branch(s,Action("bank",tuple(a)),t,r["seat"])
                                         for a in p["actions"]] for t in ts])


def fit(rows):
    x=np.asarray([r["row"]["position"]["x"] for r in rows])
    y=np.asarray([np.mean([t[1][0]-t[0][0] for t in r["outcomes"]]) for r in rows])
    scale=np.maximum(.15,np.sqrt(np.mean(x*x,axis=0)))
    u=x/scale
    w=np.linalg.solve(u.T@u+RIDGE*np.eye(u.shape[1]),u.T@y)
    return dict(w=w.tolist(),scale=scale.tolist())


def metrics(rows,model):
    out={}
    for style in (False,True):
        s=[r for r in rows if r["row"]["strict"]==style]
        m=Counter()
        pred=[float(np.asarray(r["row"]["position"]["x"])/model["scale"]@model["w"]) for r in s]
        order=sorted(range(len(s)),key=lambda i:(-sum(y-x for x,y in zip(*s[i]["row"]["position"]["forecast"])),i))
        same=set(order[:sum(x>=MARGIN for x in pred)])
        for i,r in enumerate(s):
            rec=r["row"]["position"]["recipe"]
            m["menus"]+=1
            for k,q in dict(natural=False,timing=True,fit=pred[i]>=MARGIN,equal=i in same).items():
                m[k+"_edits"]+=int(q)
                for t in r["outcomes"]:
                    m[k+"_wins"]+=t[q][0]
                    if all(z[2] is not None for z in t):
                        m[k+"_complete"]+=1
                        m[k+"_target_access"]+=rec in t[q][3]
        out[str(int(style))]=dict(m)
    return out


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    p=a.output
    init,pins=framework.setup()
    d=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
           seed=SEED,pins=pins,job=sha256(Path(__file__).read_bytes()).hexdigest(),files={},coverage={})
    with ProcessPoolExecutor(7,initializer=core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            c=list(pool.map(census,keys(fold),chunksize=2))
            d["files"][fold+"_census"]=core.write_raw(p.with_suffix(f".{fold}-census.json.gz"),c)
            d["coverage"][fold]={str(int(b)):len({r["seed"] for r in c if r["strict"]==b and r["position"]})
                                 for b in (False,True)}
            print(fold,d["coverage"][fold],flush=True)
            options=choose(c)
            if not options:
                break
            rows=list(pool.map(label,options))
            d["files"][fold+"_labels"]=core.write_raw(p.with_suffix(f".{fold}-labels.json.gz"),rows)
            if fold=="fit":
                model=fit(rows)
                path=p.with_suffix(".model.json")
                save(path,model)
                d["files"]["model"]=sha256(path.read_bytes()).hexdigest()
            d[fold]=metrics(rows,model)
            print(d[fold],flush=True)
    save(p,d)


if __name__=="__main__":
    main()
