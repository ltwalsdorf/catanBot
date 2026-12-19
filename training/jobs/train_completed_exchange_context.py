"""Test public completed rival receipts as features for focal economic decisions."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np
from simulator import Action
from train_expert_disagreement import locked,fit,predict
import train_phase_adapter_rank as prior
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_coverage_first_rank as core

SEED=43947000
BOARDS=90
QUOTA={"fit":8,"hold":6}
TAPES={"fit":6,"hold":8}
KEYS=("seed","order","seat","strict")
STAGES=("receipt","quiet")
FAMILIES=("paid","wait")
HEADS=("plain","receipts","permuted")
MARGIN=.04


def history(events,v):
    turn=v.turn
    net=[[0]*5 for _ in range(4)]
    counts=Counter()
    for e in reversed(events):
        if e.viewers is not None:
            continue
        if e.kind=="turn":
            turn-=1
            if turn<v.turn-3:
                break
            continue
        if turn==v.turn:
            continue
        if e.kind=="bank_trade":
            seat,give,take=e.data
            terms=((seat,give,take),)
        elif e.kind=="trade":
            o=e.data[0]
            if v.seat in (o.maker,o.target):
                continue
            terms=((o.maker,o.give,o.take),(o.target,o.take,o.give))
        else:
            continue
        for seat,give,take in terms:
            if seat==v.seat:
                continue
            counts[seat]+=1
            for k,(g,t) in enumerate(zip(give,take,strict=True)):
                net[seat][k]+=t-g
    roles=sorted((k for k in range(4) if k!=v.seat),
                 key=lambda k:(-v.scores[k],(k-v.seat)%4))
    h=[min(3,counts[k])/3 for k in roles]
    for k in roles:
        h.extend(max(-3,min(3,n))/3 for n in net[k])
    return ("receipt" if counts else "quiet"),h


def menu(bot,v,a,i,seen,events):
    if v.phase!="main" or v.offer is not None or a.kind not in core.KINDS:
        return {}
    context,h=history(events,v)
    if all(context+":"+family in seen for family in FAMILIES):
        return {}
    p=prior.menu(bot,v,a,i,{})
    return {context+":"+r["family"]:{**r,"stage":context,"h":h}
            for r in p.values() if context+":"+r["family"] not in seen}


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
            found.update(menu(bot,v,a,i,found,s.game.events))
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
    if v.seat!=r["seat"] or guard or locked(bot) or menu(bot,v,a,i,{},s.game.events).get(r["bucket"])!=p:
        raise ValueError("Exact phase menu failed replay")
    k,args=p["actions"][1]
    alt=Action(k,tuple(args))
    mask=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(mask*16,mask*16+n))
    outcomes=[[branch(s,m,z,r["seat"]) for m in (a,alt)] for z in tapes]
    return {**r,"position":{**p,"tapes":tapes,"rollouts":outcomes}}


def fit_models(rows):
    donor={}
    for r in rows:
        p=r["position"]
        donor.setdefault((r["strict"],p["stage"],p["family"]),[]).append(r)
    shuffled={}
    for z in donor.values():
        z=sorted(z,key=lambda r:sha256(f'{r["seed"]}/{r["seat"]}'.encode()).digest())
        for j,r in enumerate(z):
            shuffled[id(r)]=z[(j+1)%len(z)]["position"]["h"]
    model={}
    for k in HEADS:
        packed=[]
        for r in rows:
            p=r["position"]
            h=[] if k=="plain" else (p["h"] if k=="receipts" else shuffled[id(r)])
            packed.append({"position":{**p,"x":p["x"]+h}})
        model[k]=fit(packed)
    return model


def score(p,model,k):
    return predict(model[k],p["x"]+([] if k=="plain" else p["h"]))


def metrics(rows,model):
    out={}
    for strict in (False,True):
        c=Counter()
        by={st:Counter() for st in STAGES}
        for r in rows:
            if r["strict"]!=strict:
                continue
            p=r["position"]
            use={k:score(p,model,k)>=MARGIN for k in HEADS}
            for d in (c,by[p["stage"]]):
                d["positions"]+=1
                d["receipt_vs_plain"]+=use["receipts"]!=use["plain"]
                d["receipt_vs_permuted"]+=use["receipts"]!=use["permuted"]
                for j,k in enumerate(("anchor","always")):
                    d[k]+=sum(pair[j][0] for pair in p["rollouts"])
                d["pairs"]+=len(p["rollouts"])
                for k,j in use.items():
                    d[k+"_edits"]+=j
                    for i,ab in enumerate(p["rollouts"]):
                        d[k]+=ab[j][0]
                        d[k+("_first" if i<len(p["rollouts"])//2 else "_second")]+=ab[j][0]-ab[0][0]
        out[str(int(strict))]=dict(total=dict(c),by_stage={k:dict(q) for k,q in by.items()})
    return out


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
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
                report["decision"]=f"{fold}: insufficient completed-exchange/control support"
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
                report["gate"]=all(d["receipt_vs_plain"]>=6 and d["receipt_vs_permuted"]>=6 and
                                   d["receipts"]>=max(d[k] for k in ("anchor","always","plain","permuted"))+2 and
                                   min(d["receipts_first"],d["receipts_second"])>=0 for d in totals)
                report["decision"]="Advance to prospective full-game test" if report["gate"] else "Completed exchange features did not clear paired gate"
    save(a.output,report)


if __name__=="__main__":
    main()
