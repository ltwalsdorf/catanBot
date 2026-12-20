"""Fit a joint accept, decline or counter ranker on actual incoming offers."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output
from os import getenv

import numpy as np
from simulator import Action
from train_expert_disagreement import locked,fit,predict
from train_planning_v2 import save
import train_coverage_first_rank as core


SEED=45047000
BOARDS=48
QUOTA={"fit":7,"hold":6}
TAPES={"fit":6,"hold":8}
KEYS=("seed","order","seat","strict")
STAGES=("leading","other")
FAMILIES=("early","later")
HEADS=("accept","reject")
MARGIN=.04
from planning_v2 import production
from simulator import covers
from train_incoming_response_rank import describe,detailed
from train_distinct_turn_plans import memory
from train_incoming_response_rank import branch as reply_branch


def menu(bot,v,anchor,i,seen):
    if (v.phase!="main" or v.offer is None or v.offer.target!=v.seat or max(v.scores)>=9
        or anchor.kind!="counter" or len(anchor.args)!=3
        or Action("accept") not in v.actions or Action("reject") not in v.actions
        or Action("counter") not in v.actions
        or anchor.args[0]!=v.offer.maker or not covers(v.hand,anchor.args[1])):
        return {}
    p,m=v.seat,v.offer.maker
    stage="leading" if v.scores[m]==max(v.scores[j] for j in range(4) if j!=p) else "other"
    fam="early" if v.turn<28 else "later"
    cell=stage+":"+fam
    if cell in seen:
        return {}
    acts=(anchor,Action("accept"),Action("reject"))
    rates=production(v.board,v.buildings,v.robber)
    base=describe(v,anchor)+detailed(v,anchor,rates)
    head=[v.turn/100,v.scores[p]/10,v.scores[m]/10,max(v.scores)/10,v.hand_sizes[p]/12,v.hand_sizes[m]/12]
    features=[head+[y-x for x,y in zip(base,describe(v,b)+detailed(v,b,rates),strict=True)]
              for b in acts[1:]]
    actions=json.loads(json.dumps([core.packed(a) for a in acts]))
    offer=json.loads(json.dumps([m,p,v.offer.give,v.offer.take]))
    return {cell:dict(step=i,turn=v.turn,stage=stage,family=fam,actions=actions,offer=offer,x=features)}


def census(keys):
    s=core.source(*keys)
    p=keys[2]
    found={}
    for i in range(20000):
        if s.game.winner is not None or len(found)==len(STAGES)*len(FAMILIES):
            return {**dict(zip(KEYS,keys,strict=True)),"menus":found}
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==p and not guard and not locked(bot):
            found.update(menu(bot,v,a,i,found))
        s.advance(a)
    raise ValueError("Unfinished source")

def coverage(rows):
    return {str(int(s)):{k:dict(games=sum(k in r["menus"] for r in rows if r["strict"]==s),
                boards=len({r["seed"] for r in rows if r["strict"]==s and k in r["menus"]}))
            for k in (p+":"+f for p in STAGES for f in FAMILIES)} for s in (False,True)}


def select(rows,fold):
    out=[]
    for strict in (False,True):
        used=set()
        for k in (p+":"+f for p in STAGES for f in FAMILIES):
            pool=[r for r in rows if r["strict"]==strict and k in r["menus"]]
            local=set()
            c=Counter()
            for _ in range(QUOTA[fold]):
                avail=[r for r in pool if r["seed"] not in local and (r["seed"],r["seat"]) not in used]
                if not avail:
                    return []
                r=min(avail,key=lambda q:(c["seat",q["seat"]]+c["order",q["order"]],
                              sha256(f'{k}/{q["seed"]}/{q["seat"]}'.encode()).digest()))
                local.add(r["seed"])
                used.add((r["seed"],r["seat"]))
                c.update([("seat",r["seat"]),("order",r["order"])])
                out.append({**{z:r[z] for z in KEYS},"bucket":k,"position":r["menus"][k]})
    return out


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
    if v.seat!=r["seat"] or guard or locked(bot) or menu(bot,v,a,i,{}).get(r["bucket"])!=p:
        raise ValueError("Exact phase menu failed replay")
    moves=[a,Action("accept"),Action("reject")]
    for m in moves:
        s.game.validate(m)
    mask=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(mask*16,mask*16+n))
    memo=memory(s)
    outcomes=[[reply_branch(s,memo,m,z,r["seat"]) for m in moves] for z in tapes]
    return {**r,"position":{**p,"tapes":tapes,"rollouts":[[a for a,_ in t] for t in outcomes],
                "closures":[[n for _,n in t] for t in outcomes]}}



def fit_models(rows):
    m={}
    for j,key in enumerate(HEADS,1):
        m[key]=fit([{"position":dict(x=r["position"]["x"][j-1],
                      rollouts=[[x[0],x[j]] for x in r["position"]["rollouts"]])} for r in rows])
    return m


def metrics(rows,model):
    result={}
    for strict in (False,True):
        c=Counter()
        for r in rows:
            if r["strict"]!=strict:
                continue
            p=r["position"]
            q=[predict(model[k],p["x"][j]) for j,k in enumerate(HEADS)]
            a,b=[j if q[j-1]>=MARGIN else 0 for j in (1,2)]
            j=(1 if q[0]>=q[1] else 2) if max(q)>=MARGIN else 0
            c["accept_edits"]+=a>0; c["reject_edits"]+=b>0
            c["joint_edits"]+=j>0
            c["joint_accept"]+=j==1; c["joint_reject"]+=j==2
            c["different_accept"]+=j!=a; c["different_reject"]+=j!=b
            c["positions"]+=1
            for i,t in enumerate(p["rollouts"]):
                for k,u in dict(anchor=0,always_accept=1,always_reject=2,
                                accept=a,reject=b,joint=j).items():
                    c[k]+=t[u][0]
                    c[k+"_closes"]+=p["closures"][i][u]
                c["pairs"]+=1
                c["joint_first" if i<len(p["rollouts"])//2 else "joint_second"]+=t[j][0]-t[0][0]
        result[str(int(strict))]=dict(total=dict(c))
    return result


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=int(getenv("CATAN_WORKERS","7")))
    a=ap.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    d=Path("docs")
    cat={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    config,graph=[(d/cat[k]["path"]).read_bytes() for k in (core.CONTROL,"graph-imitation")]
    if sha256(config).hexdigest()!=core.PIN:
        raise ValueError("Wrong incumbent")
    report=dict(seed=SEED,boards=BOARDS,quotas=QUOTA,tapes=TAPES,files={},coverage={},gate=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins={k:sha256(b).hexdigest() for k,b in dict(champion=config,graph=graph,
                    simulator=Path("simulator.py").read_bytes(),job=Path(__file__).read_bytes()).items()})
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,
                             initargs=(str(d/"runtime"),json.loads(config),graph)) as pool:
        for fold,off in (("fit",0),("hold",2000)):
            jobs=[(SEED+off+i,i%6,p,b) for i in range(BOARDS) for p in range(4) for b in (False,True)]
            rows=list(pool.map(census,jobs,chunksize=2))
            report["files"][fold+"_census"]=core.write_raw(a.output.with_suffix(f".{fold}-census.json.gz"),rows)
            report["coverage"][fold]=coverage(rows)
            chosen=select(rows,fold)
            print(fold,report["coverage"][fold],"selected",len(chosen),flush=True)
            if not chosen:
                report["decision"]=f"{fold}: insufficient trade strata coverage"
                break
            labels=list(pool.map(label,((r,TAPES[fold]) for r in chosen),chunksize=1))
            report["files"][fold+"_labels"]=core.write_raw(a.output.with_suffix(f".{fold}-labels.json.gz"),labels)
            if fold=="fit":
                m=fit_models(labels)
                path=a.output.with_suffix(".model.json")
                save(path,m)
                report["files"]["model"]=sha256(path.read_bytes()).hexdigest()
            report[fold]=metrics(labels,m)
            print(fold,{k:v["total"] for k,v in report[fold].items()},flush=True)
            if fold=="hold":
                totals=[v["total"] for v in report[fold].values()]
                report["gate"]=all(d["joint_edits"]>=6 and min(d["different_accept"],d["different_reject"])>=4
                                   and d["joint"]>=max(d[k] for k in ("anchor","always_accept","always_reject","accept","reject"))+2
                                   and min(d["joint_first"],d["joint_second"])>=0 for d in totals)
                report["decision"]="Advance to prospective full-game test" if report["gate"] else "Joint trade response did not clear paired gate"
    save(a.output,report)


if __name__=="__main__":
    main()
