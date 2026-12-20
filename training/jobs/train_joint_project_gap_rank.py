"""Train a ranker with public two-project funding gaps on legal economic actions."""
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
import train_phase_adapter_rank as prior
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_coverage_first_rank as core

SEED=44847000
BOARDS=72
QUOTA={"fit":8,"hold":6}
TAPES={"fit":6,"hold":8}
KEYS=("seed","order","seat","strict")
STAGES=("near","far")
FAMILIES=("paid","wait")
HEADS=("plain","portfolio","permuted")
MARGIN=.04


PAIRS=(("city","settlement"),("city","buy"),("settlement","buy"))

def gaps(v,node,action):
    p=v.seat
    eligible={
        "city": node.buildings.count((p,2))<4 and node.buildings.count((p,1))>0,
        "settlement": bool(core.access(node.buildings,node.roads,p)),
        "buy": v.development_remaining>int(action.kind=="buy"),
    }
    distance=[]
    mask=[]
    for a,b in PAIRS:
        possible=eligible[a] and eligible[b]
        mask.append(int(possible))
        cost=[x+y for x,y in zip(core.COSTS[a],core.COSTS[b],strict=True)]
        distance.append(sum(max(0,c-h) for c,h in zip(cost,node.hand,strict=True)) if possible else 10)
    return distance,mask


def menu(bot,v,a,i,seen):
    if v.phase!="main" or v.offer is not None or max(v.scores)>=9 or a.kind not in core.KINDS:
        return {}
    root=core.initial(v)
    base,m=gaps(v,root,Action("end"))
    context="near" if min(base)<=4 else "far"
    if all(context+":"+family in seen for family in FAMILIES):
        return {}
    props=prior.menu(bot,v,a,i,{})
    if not props:
        return {}
    anchor,avail=gaps(v,root if a.kind=="end" else core.pay(v,root,a),a)
    out={}
    for r in props.values():
        key=context+":"+r["family"]
        if key in seen:
            continue
        k,args=r["actions"][1]
        b=Action(k,tuple(args))
        nxt,g=gaps(v,root if k=="end" else core.pay(v,root,b),b)
        h=[*(x/10 for x in anchor),*((x-y)/10 for x,y in zip(nxt,anchor,strict=True)),
           *avail,*(x-y for x,y in zip(g,avail,strict=True))]
        out[key]={**r,"stage":context,"h":h}
    return out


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
            h=[] if k=="plain" else (p["h"] if k=="portfolio" else shuffled[id(r)])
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
                d["portfolio_vs_plain"]+=use["portfolio"]!=use["plain"]
                d["portfolio_vs_permuted"]+=use["portfolio"]!=use["permuted"]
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
                report["decision"]=f"{fold}: insufficient joint funding context support"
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
                report["gate"]=all(d["portfolio_vs_plain"]>=6 and d["portfolio_vs_permuted"]>=6 and
                                   d["portfolio"]>=max(d[k] for k in ("anchor","always","plain","permuted"))+2 and
                                   min(d["portfolio_first"],d["portfolio_second"])>=0 for d in totals)
                report["decision"]="Advance to prospective full-game test" if report["gate"] else "Joint funding features did not clear paired gate"
    save(a.output,report)


if __name__=="__main__":
    main()
