"""Learn when to commit to a maritime exchange immediately followed by a build."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

import numpy as np

from simulator import Action
from planning_certified_finish import advance, steps
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch, dice, memory, sampled_future
import train_coverage_first_rank as core
import train_graph_proposal_strata as setup_ref
import train_menu_relative_rank as design

SEED=47647000
BOARDS=72
TAPES=design.TAPES
KEYS=design.KEYS
STAGES=design.STAGES
BUILDS=("road","settlement","city")


def menu(bot,v,natural,i,seen):
    seat=v.seat
    vp=v.scores[seat]
    if (v.phase!="main" or v.offer is not None or not 4<=vp<=7 or max(v.scores)>=9
            or natural.kind not in design.KINDS or natural not in v.actions
            or any(a.kind in ("city","settlement") for a in v.actions)):
        return {}
    swaps=[m for m in v.actions if m.kind=="bank"]
    if not swaps:
        return {}
    value=bot.score(v,natural)
    if value>=100:
        return {}
    root=core.initial(v)
    prior=set(core.access(root.buildings,root.roads,seat))
    candidates=[]
    for first in swaps:
        fscore=bot.score(v,first)
        if not value-8<=fscore<100:
            continue
        mid=advance(root,seat,v.board,first)
        for tail in steps(mid,seat,v.board,bank=False):
            if tail.kind not in BUILDS or tail in v.actions:
                continue
            out=advance(mid,seat,v.board,tail)
            if out.road_holder!=root.road_holder or core.score(out,seat)>=10:
                continue
            gained=len(set(core.access(out.buildings,out.roads,seat))-prior)
            if tail.kind=="road" and not gained:
                continue
            production=sum(core.production(v.board,out.buildings,v.robber)[seat])
            port=sum(4-core.bank_rate(v.board.ports,out.buildings,seat,r) for r in range(5))
            key=(tail.kind!="road", production+.12*gained+.035*sum(out.hand)+.03*port,
                 fscore,first.args,tail.kind,tail.args)
            candidates.append((key,first,tail,out,gained,production,port,fscore))
    if not candidates:
        return {}
    _,first,tail,out,new,production,port,fscore=max(candidates,key=lambda e:e[0])
    stage=STAGES[int(vp>=6)]
    cid=f"{stage}:{natural.kind}/{tail.kind}"
    if cid in seen:
        return {}
    rival=max(x for j,x in enumerate(v.scores) if j!=seat)
    x=[(vp-5.5)/3,(vp-rival)/4,v.turn/100,sum(v.hand)/12,sum(out.hand)/12,
       production-sum(core.production(v.board,root.buildings,v.robber)[seat]),port/10,
       new/3,(fscore-value)/10, float(first==natural),
       *(float(tail.kind==k) for k in BUILDS)]
    return {cid:dict(key=cid,stage=stage,step=i,turn=v.turn,
                     actions=[core.packed(g) for g in (natural,first,tail)],x=x)}


def jobs(fold):
    return [(SEED+2000*(fold=="hold")+i,i%6,j,s) for i in range(BOARDS)
            for j in range(4) for s in (False,True)]


def census(keys):
    s=core.source(*keys)
    found={}
    for i in range(20000):
        if s.game.winner is not None:
            return {**dict(zip(KEYS,keys,strict=True)),"menus":found}
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and not guard and not locked(bot):
            found.update(menu(bot,v,a,i,found))
        s.advance(a)
    raise ValueError("Unfinished source")


def commit(s,first,tail,t,seat,turn):
    sim=deepcopy(s,memory(s))
    g=sim.game
    g.dice=dice(t^0x326D59)
    sampled_future(g,t^0x326D3A)
    g.validate(first)
    sim.advance(first)
    if g.winner is not None:
        raise ValueError("Unexpected instant win during swap")
    b,v=sim.decision()
    if v.seat!=seat or v.turn!=turn or tail not in v.actions:
        raise ValueError("Planned build was not live and legal")
    guard=locked(b)
    a=b.choose(v)
    forced=not guard and not locked(b) and a!=tail
    if forced:
        a=tail
    sim.advance(a)
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),g.turn,int(forced),int(a==tail)]
        b,v=sim.decision()
        sim.advance(b.choose(v))
    raise ValueError("Unfinished package continuation")


def label(task):
    r,n=task
    s=core.source(*(r[k] for k in KEYS))
    q=r["position"]
    for step in range(q["step"]+1):
        b,v=s.decision()
        guard=locked(b)
        a=b.choose(v)
        if step!=q["step"]:
            s.advance(a)
    if v.seat!=r["seat"] or guard or locked(b) or menu(b,v,a,step,{}).get(q["key"])!=q:
        raise ValueError("Exact commitment menu failed replay")
    a,first,tail=(Action(k,tuple(args)) for k,args in q["actions"])
    ts=design.tapes(r,n)
    outcomes=[]
    for t in ts:
        natural=branch(s,a,t,v.seat)
        prefix=natural if a==first else branch(s,first,t,v.seat)
        whole=commit(s,first,tail,t,v.seat,v.turn)
        if not whole[2] and whole[:2]!=prefix:
            raise ValueError("Identical action must replay identically")
        outcomes.append([natural,prefix,whole])
    return {**r,"position":{**q,"tapes":ts,"rollouts":outcomes}}


def fit(data):
    x=np.asarray([[1,*r["position"]["x"]] for r in data])
    y=np.asarray([[v[0] for v in g] for r in data for g in r["position"]["rollouts"]])
    counts={len(r["position"]["tapes"]) for r in data}
    n,=counts
    y=y.reshape(len(x),n,3).mean(axis=1)
    scale=np.maximum(.2,np.sqrt(np.square(x).mean(axis=0)))
    u=x/scale
    w=np.linalg.solve(u.T@u/len(u)+.65*np.eye(u.shape[1]),u.T@(y[:,1:]-y[:,[0]])/len(u))
    return {"scale":scale.tolist(),"weights":w.tolist()}


def metrics(data,model):
    report={}
    for strict in (False,True):
        c=Counter()
        for r in data:
            if r["strict"]!=strict:
                continue
            p=r["position"]
            s=np.asarray([1,*p["x"]])/model["scale"]@model["weights"]
            k=0 if max(s)<.045 else (2 if s[1]>s[0] else 1)
            c["menus"]+=1
            c["selected_prefix"]+=int(k==1)
            c["selected_commit"]+=int(k==2)
            for i,row in enumerate(p["rollouts"]):
                c["tapes"]+=1
                c["forced_tails"]+=row[2][2]
                c["completed_tails"]+=row[2][3]
                for arm,j in (("natural",0),("prefix",1),("commit",2),("ranker",k)):
                    w=row[j][0]
                    c[arm]+=w
                    c[arm+("_first" if i<len(p["tapes"])//2 else "_second")]+=w-row[0][0]
        report[str(int(strict))]=dict(c)
    return report


def gate(m):
    return all(c["selected_commit"]>=2 and c["ranker"]>=max(c["natural"],c["prefix"],c["commit"])+2
               and min(c["ranker_first"],c["ranker_second"])>=0 for c in m.values())


def setup():
    init,pins=setup_ref.setup()
    pins["framework"]=pins.pop("job")
    pins["job"]=sha256(Path(__file__).read_bytes()).hexdigest()
    return init,pins


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    init,pins=setup()
    p=a.output
    report=dict(seed=SEED,boards=BOARDS,quota=design.QUOTA,tapes=TAPES,files={},coverage={},gate=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),pins=pins)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            rows=list(pool.map(census,jobs(fold),chunksize=2))
            report["files"][fold+"_census"]=core.write_raw(p.with_suffix(f".{fold}-census.json.gz"),rows)
            report["coverage"][fold]=design.coverage(rows)
            selected=design.select(rows,fold)
            print(fold,report["coverage"][fold],"selected",len(selected),flush=True)
            if not selected:
                report["decision"]=f"{fold}: insufficient stage coverage"
                break
            data=list(pool.map(label,((r,TAPES[fold]) for r in selected),chunksize=1))
            report["files"][fold+"_labels"]=core.write_raw(p.with_suffix(f".{fold}-labels.json.gz"),data)
            if fold=="fit":
                m=fit(data)
                mp=p.with_suffix(".model.json")
                save(mp,m)
                report["files"]["model"]=sha256(mp.read_bytes()).hexdigest()
            report[fold]=metrics(data,m)
            print(fold,report[fold],flush=True)
            if fold=="hold":
                report["gate"]=gate(report[fold])
                report["decision"]="Queue fresh 1008-game comparison" if report["gate"] else "No advancement from diagnostic"
        save(p,report)


if __name__=="__main__":
    main()
