"""Compare own-vs-counterparty point progression as a target for trade responses."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

import numpy as np

from simulator import Action
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_recent_pooled_economic_rank import dice,memory,sampled_future
import train_coverage_first_rank as core
import train_graph_proposal_strata as setup_ref
import train_incoming_response_rank as replies
import train_menu_relative_rank as design

SEED=48047000
BOARDS=66
KEYS=design.KEYS
TAPES=design.TAPES
STAGES=("other","leading")
QUOTA=design.QUOTA
HEADS=("terminal","own","race")
ARMS=("natural","alternate",*HEADS,"terminal_matched","own_matched")
AUX=.20
MARGIN=.045


def menu(bot,v,a,i,seen):
    if v.offer is None or v.turn%4!=v.offer.maker or not 3<=v.scores[v.seat]<=8:
        return {}
    p,m=v.seat,v.offer.maker
    stage=STAGES[int(v.scores[m]==max(x for j,x in enumerate(v.scores) if j!=p))]
    opts=replies.realize(bot,v,a,{},i)
    if not opts:
        return {}
    d,q=next(iter(opts.items()))
    key=stage+":"+d
    if key in seen:
        return {}
    # Add only public/pre-action context. No opponent cards or realized future.
    x=[1,*q["x"],(v.scores[p]-v.scores[m])/5,((p-m)%4)/3,
       int(v.road_award==m),int(v.army_award==m)]
    return {key:{**q,"key":key,"stage":stage,"x":x}}


def jobs(fold):
    return [(SEED+2000*(fold=="hold")+i,i%6,p,s) for i in range(BOARDS)
            for p in range(4) for s in (False,True)]


def trace(keys,record=None):
    sim=core.source(*keys)
    found={}
    for i in range(20000):
        if sim.game.winner is not None:
            if record is not None:
                raise ValueError("Source ended before replay target")
            return {**dict(zip(KEYS,keys,strict=True)),"menus":found}
        b,v=sim.decision()
        guard=locked(b)
        a=b.choose(v)
        if v.seat==keys[2] and not guard and not locked(b):
            marked=menu(b,v,a,i,found if record is None else {})
            if record is not None and i==record["step"]:
                if marked.get(record["key"])!=record:
                    raise ValueError("Literal trade response did not replay")
                return sim,v,a
            found.update(marked)
        sim.advance(a)
    raise ValueError("Unfinished trajectory")


def branch(sim,action,t,seat,maker):
    s=deepcopy(sim,memory(sim))
    g=s.game
    g.dice=dice(t^0x316991)
    sampled_future(g,t^0x316DE08)
    source=g.turn
    if g.active!=maker or g.offer is None or g.offer.target!=seat:
        raise ValueError("Expected natural incoming quote on its maker's turn")
    checkpoint=source+(seat-maker)%4+1
    basis=[g.score(i,False) for i in (seat,maker)]
    observed=None
    finish=None
    trade=0
    pending=True

    def apply(move):
        nonlocal pending,trade
        offset=len(g.events)
        s.advance(move)
        if pending:
            for e in g.events[offset:]:
                if e.kind=="trade" and {e.data[0].target,e.data[0].maker}=={seat,maker}:
                    trade=1
            pending=g.offer is not None

    g.validate(action)
    apply(action)
    for _ in range(20000):
        if finish is None and (g.turn>=source+1 or g.winner is not None):
            finish=g.score(maker,False)-basis[1]
        if observed is None and (g.turn>=checkpoint or g.winner is not None):
            observed=[g.turn,int(g.turn>=checkpoint),g.score(seat,False)-basis[0],
                      g.score(maker,False)-basis[1]]
        if g.winner is not None:
            return [int(g.winner==seat),g.turn,trade,finish,*observed]
        b,v=s.decision()
        apply(b.choose(v))
    raise ValueError("Unfinished paired continuation")


def label(task):
    r,n=task
    p=r["position"]
    s,v,a=trace(tuple(r[k] for k in KEYS),p)
    b=Action(p["actions"][1][0])
    if b not in v.actions:
        raise ValueError("Illegal literal alternate")
    ts=design.tapes(r,n)
    out=[[branch(s,j,t,r["seat"],p["offer"][0]) for j in (a,b)] for t in ts]
    return {**r,"position":{**p,"tapes":ts,"rollouts":out}}


def signals(row):
    w,_,_,_,_,_,own,maker=row
    return w,max(-2,min(2,own))/2,max(-2,min(2,own-maker))/2


def fit(data):
    m={}
    samples=[r["position"] for r in data]
    x=np.asarray([p["x"] for p in samples])
    scale=np.maximum(.15,np.sqrt(np.square(x).mean(axis=0)))
    u=x/scale
    y=np.asarray([[np.asarray(signals(b))-np.asarray(signals(a)) for a,b in q["rollouts"]] for q in samples]).mean(axis=1)
    lhs=u.T@u/len(u)+.65*np.eye(u.shape[1])
    for j,k in enumerate(HEADS):
        m[k]=np.linalg.solve(lhs,u.T@(y[:,0]+(AUX*y[:,j] if j else 0))/len(u)).tolist()
    return dict(scale=scale.tolist(),weights=m)


def metrics(data,m):
    out={}
    for s in (False,True):
        p=[r["position"] for r in data if r["strict"]==s]
        score={k:[float(np.asarray(q["x"])/m["scale"]@m["weights"][k]) for q in p] for k in HEADS}
        use={k:[x>=MARGIN for x in score[k]] for k in HEADS}
        matched={k:set(sorted(range(len(p)),key=lambda i:(-score[k][i],i))[:sum(use["race"])]) for k in HEADS[:2]}
        c=Counter()
        for i,q in enumerate(p):
            pick=(False,True,*(use[k][i] for k in HEADS),*(i in matched[k] for k in HEADS[:2]))
            c["menus"]+=1
            c["tapes"]+=len(q["tapes"])
            c["relative_discordant_menus"]+=any(signals(a)[2]!=signals(b)[2] for a,b in q["rollouts"])
            c["maker_delta_menus"]+=any(a[7]!=b[7] for a,b in q["rollouts"])
            c["maker_same_turn_menus"]+=any(a[3]!=b[3] for a,b in q["rollouts"])
            c["diff_terminal"]+=pick[4]!=pick[5]
            c["diff_own"]+=pick[4]!=pick[6]
            for k,b in zip(ARMS,pick,strict=True):
                c[k+"_edits"]+=int(b)
                for j,z in enumerate(q["rollouts"]):
                    w,_,closed,_,_,ok,own,maker=z[b]
                    c[k]+=w
                    c[k+"_closes"]+=closed
                    c[k+"_censored"]+=not ok
                    c[k+"_own_delta"]+=own
                    c[k+"_maker_delta"]+=maker
                    c[k+("_first" if j<len(q["tapes"])//2 else "_second")]+=w-z[0][0]
        out[str(int(s))]=dict(c)
    return out


def gate(m):
    return all(c["maker_delta_menus"]>=4 and min(c["diff_terminal"],c["diff_own"])>=2
               and c["race"]>=max(c[k] for k in ARMS if k!="race")+2
               and min(c["race_first"],c["race_second"])>=0 for c in m.values())


def setup():
    init,pins=setup_ref.setup()
    pins["framework"]=pins.pop("job")
    pins["offer_menu"]=sha256(Path(replies.__file__).read_bytes()).hexdigest()
    pins["job"]=sha256(Path(__file__).read_bytes()).hexdigest()
    return init,pins


def coverage(rows):
    return {str(int(s)):{stage:len({r["seed"] for r in rows if r["strict"]==s
        and any(u["stage"]==stage for u in r["menus"].values())}) for stage in STAGES} for s in (False,True)}


def select(rows,fold):
    sel=[]
    for strict in (False,True):
        boards=set()
        for st in reversed(STAGES):
            counts=Counter()
            for _ in range(QUOTA[fold]):
                options=[(r,q) for r in rows if r["strict"]==strict and r["seed"] not in boards
                         for q in r["menus"].values() if q["stage"]==st]
                if not options:
                    return []
                def rank(z):
                    r,q=z
                    return (counts[q["key"]],counts["seat",r["seat"]]+counts["order",r["order"]],
                            sha256(f'{r["seed"]}/{r["seat"]}/{q["key"]}'.encode()).digest())
                r,q=min(options,key=rank)
                boards.add(r["seed"])
                counts.update([q["key"],("seat",r["seat"]),("order",r["order"])])
                sel.append({**{k:r[k] for k in KEYS},"position":q})
    return sel


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    p=a.output
    init,pins=setup()
    report=dict(seed=SEED,boards=BOARDS,quota=QUOTA,tapes=TAPES,aux=AUX,files={},coverage={},gate=False,
                pins=pins,base=check_output(["git","rev-parse","HEAD"],text=True).strip())
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            data=list(pool.map(trace,jobs(fold),chunksize=2))
            report["files"][fold+"_census"]=core.write_raw(p.with_suffix(f".{fold}-census.json.gz"),data)
            report["coverage"][fold]=coverage(data)
            sel=select(data,fold)
            print(fold,report["coverage"][fold],"selected",len(sel),flush=True)
            if not sel:
                report["decision"]=f"{fold}: insufficient legal offer coverage"
                break
            rows=list(pool.map(label,((r,TAPES[fold]) for r in sel),chunksize=1))
            report["files"][fold+"_labels"]=core.write_raw(p.with_suffix(f".{fold}-labels.json.gz"),rows)
            if fold=="fit":
                m=fit(rows)
                mp=p.with_suffix(".model.json")
                save(mp,m)
                report["files"]["model"]=sha256(mp.read_bytes()).hexdigest()
            report[fold]=metrics(rows,m)
            print(fold,report[fold],flush=True)
            if fold=="hold":
                report["gate"]=gate(report[fold])
                report["decision"]="Queue fresh 1008-game comparison" if report["gate"] else "No advancement from diagnostic"
        save(p,report)


if __name__=="__main__":
    main()
