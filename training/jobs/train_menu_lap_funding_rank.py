"""Fit frozen one-lap funding features against marginally independent controls."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from math import prod
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

import numpy as np

from simulator import Action, COSTS, covers
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_coverage_first_rank as core
import train_graph_proposal_strata as setup_ref

SEED=47547000
BOARDS=48
QUOTA={"fit":8,"hold":6}
TAPES={"fit":6,"hold":8}
KEYS=("seed","order","seat","strict")
STAGES=("four-five","six-seven")
KINDS=("road","buy","bank","end")
MARGIN=.045
ARMS=("anchor","top","runner","bare","bare_matched","independent","independent_matched","joint")


from train_project_menu_rank import rates
from train_offer_port_funding_rank import available_goals
from train_menu_relative_rank import menu, census, coverage, select, picked

GOALS=("city","settlement","buy")
HEADS=("bare","independent","joint")

def receipts(hand,draws,cap,n=4):
    """Exact integer-mass convolution, conditional on no seven; freeze payout table."""
    table={tuple(min(h,c) for h,c in zip(hand,cap,strict=True)):1}
    mix=Counter()
    for w,g in draws:
        mix[tuple(g)]+=w
    for _ in range(n):
        next_table=Counter()
        for h,count in table.items():
            for g,w in mix.items():
                dest=tuple(min(x+y,c) for x,y,c in zip(h,g,cap,strict=True))
                next_table[dest]+=w*count
        table=next_table
    return table


def independent(table):
    """Preserve EACH resource marginal exactly, removing dependence across resources."""
    marginals=[Counter() for _ in range(5)]
    for hand,w in table.items():
        for i,c in enumerate(hand):
            marginals[i][c]+=w
    return {tuple(t[0] for t in row):prod(t[1] for t in row)
            for row in product(*(tuple(m.items()) for m in marginals))}


def chance(table,recipes):
    totals=[0]*(len(GOALS)+3)
    mass=sum(table.values())
    have_all=bool(recipes[0] and recipes[1])
    for h,w in table.items():
        funded=[bool(c and covers(h,c)) for c in recipes]
        for i,f in enumerate(funded):
            totals[i]+=w*f
        totals[3]+=w*(funded[0] or funded[1])
        totals[4]+=w*bool(have_all and covers(h,tuple(x+y for x,y in zip(recipes[0],recipes[1],strict=True))))
        totals[5]+=w*any(bool(recipes[i] and recipes[2] and
                             covers(h,tuple(x+y for x,y in zip(recipes[i],recipes[2],strict=True))))
                         for i in (0,1))
    return [round(x/mass,12) for x in totals]


def public_features(v,actions):
    root=core.initial(v)
    p=v.seat
    out={k:[] for k in ("independent","joint")}
    for a in actions:
        node=root if a.kind=="end" else core.pay(v,root,a)
        # Settlement access can change after a road, but no extra road is assumed.
        own=set(available_goals(v,p))
        if (node.buildings.count((p,1))<5 and core.access(node.buildings,node.roads,p)):
            own.add("settlement")
        if v.development_remaining>int(a.kind=="buy"):
            own.add("buy")
        recipes=[COSTS[k] if k in own else None for k in GOALS]
        cap=tuple(sum(c[i] for c in recipes if c) for i in range(5))
        draws=[(w,tuple(g)) for w,g,_ in rates(v,node) if w!=6]
        if sum(w for w,_ in draws)!=30:
            raise ValueError("Expected ordered dice rolls except seven")
        table=receipts(node.hand,draws,cap)
        out["joint"].append(chance(table,recipes))
        out["independent"].append(chance(independent(table),recipes))
    return out


def jobs(fold):
    return [(SEED+2000*(fold=="hold")+i,i%6,j,s) for i in range(BOARDS)
            for j in range(4) for s in (False,True)]


def tapes(r,n):
    key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+r["position"]["step"]
    return list(range(key*16,key*16+n))


def label(job):
    r,n=job
    s=core.source(*(r[k] for k in KEYS))
    p=r["position"]
    for i in range(p["step"]+1):
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if i!=p["step"]:
            s.advance(a)
    if v.seat!=r["seat"] or guard or locked(bot) or menu(bot,v,a,i,{}).get(p["key"])!=p:
        raise ValueError("Exact three-way menu failed replay")
    options=[Action(k,tuple(args)) for k,args in p["actions"]]
    forecast=public_features(v,options)
    keys=tapes(r,n)
    result=[[branch(s,m,t,r["seat"]) for m in options] for t in keys]
    return {**r,"position":{**p,"forecast":forecast,"tapes":keys,"rollouts":result}}



def feature(p,head):
    main=np.asarray(p["x"])
    if head=="bare":
        return main
    return np.column_stack((main,p["forecast"][head]))


def fit_models(rows):
    models={}
    pp=[r["position"] for r in rows]
    for head in HEADS:
        pairs=[]
        for p in pp:
            x=feature(p,head)
            y=np.asarray(p["rollouts"])[:,:,0].mean(axis=0)
            pairs.extend((x[b]-x[a],y[b]-y[a]) for a,b in ((0,1),(0,2),(1,2)))
        x,y=map(np.asarray,zip(*pairs,strict=True))
        scale=np.maximum(.15,np.sqrt(np.square(x).mean(axis=0)))
        z=x/scale
        w=np.linalg.solve(z.T@z/len(z)+.45*np.eye(z.shape[1]),z.T@y/len(z))
        models[head]=dict(scale=scale.tolist(),weights=w.tolist())
    return models


def scores(p,m,head):
    x=feature(p,head)
    return (x-x[0])/np.asarray(m[head]["scale"])@m[head]["weights"]


def metrics(rows,m):
    out={}
    for strict in (False,True):
        sample=[r["position"] for r in rows if r["strict"]==strict]
        raw={k:[scores(p,m,k) for p in sample] for k in HEADS}
        picks={k:list(map(picked,x)) for k,x in raw.items()}
        budget=sum(i!=0 for i in picks["joint"])
        for h in ("bare","independent"):
            z=raw[h]
            best=[max((1,2),key=lambda j:(s[j],-j)) for s in z]
            chosen=set(sorted(range(len(z)),key=lambda j:(-z[j][best[j]],j))[:budget])
            picks[h+"_matched"]=[b if j in chosen else 0 for j,b in enumerate(best)]
        c=Counter()
        for i,p in enumerate(sample):
            c["menus"]+=1
            c["tapes"]+=len(p["rollouts"])
            c["different_vs_independent"]+=picks["joint"][i]!=picks["independent_matched"][i]
            c["different_vs_bare"]+=picks["joint"][i]!=picks["bare_matched"][i]
            selected={"anchor":0,"top":1,"runner":2,**{h:q[i] for h,q in picks.items()}}
            for arm,j in selected.items():
                c[arm+"_edits"]+=int(j!=0)
                for k,results in enumerate(p["rollouts"]):
                    c[arm]+=results[j][0]
                    c[arm+("_first" if k<len(p["rollouts"])//2 else "_second")]+=results[j][0]-results[0][0]
        out[str(int(strict))]=dict(c)
    return out


def gate(m):
    return all(c["different_vs_independent"]>=2 and c["different_vs_bare"]>=2
               and c["joint"]>=max(c[k] for k in ARMS[:-1])+2
               and min(c["joint_first"],c["joint_second"])>=0 for c in m.values())


def setup():
    init,pins=setup_ref.setup()
    pins["framework"]=pins.pop("job")
    pins["job"]=sha256(Path(__file__).read_bytes()).hexdigest()
    pins["menu"]=sha256(Path(menu.__code__.co_filename).read_bytes()).hexdigest()
    return init,pins


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    init,pins=setup()
    p=a.output
    report=dict(seed=SEED,boards=BOARDS,quota=QUOTA,tapes=TAPES,files={},coverage={},gate=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),pins=pins)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            rows=list(pool.map(census,jobs(fold),chunksize=2))
            report["files"][fold+"_census"]=core.write_raw(p.with_suffix(f".{fold}-census.json.gz"),rows)
            report["coverage"][fold]=coverage(rows)
            picked_rows=select(rows,fold)
            print(fold,report["coverage"][fold],"selected",len(picked_rows),flush=True)
            if not picked_rows:
                report["decision"]=f"{fold}: insufficient stage coverage"
                break
            labels=list(pool.map(label,((r,TAPES[fold]) for r in picked_rows),chunksize=1))
            report["files"][fold+"_labels"]=core.write_raw(p.with_suffix(f".{fold}-labels.json.gz"),labels)
            if fold=="fit":
                model=fit_models(labels)
                mp=p.with_suffix(".model.json")
                save(mp,model)
                report["files"]["model"]=sha256(mp.read_bytes()).hexdigest()
            report[fold]=metrics(labels,model)
            print(fold,report[fold],flush=True)
            if fold=="hold":
                report["gate"]=gate(report[fold])
                report["decision"]="Queue fresh 1008-game prospective comparison" if report["gate"] else "No advancement"
    save(p,report)


if __name__=="__main__":
    main()
