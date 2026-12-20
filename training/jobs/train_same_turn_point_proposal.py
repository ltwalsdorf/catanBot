"""Test selecting the economic alternative by the exact point it leaves affordable."""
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
from planning_certified_finish import steps
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_coverage_first_rank as core


SEED=44947000
BOARDS=84
QUOTA={"fit":7,"hold":6}
TAPES={"fit":6,"hold":8}
KEYS=("seed","order","seat","strict")
STAGES=("city","settlement")
FAMILIES=("opens","retains")
HEADS=("score","route")
MARGIN=.04
NONPOINT=("bank","road","buy","end")


def available_points(v,node):
    return tuple(m for m in steps(node,v.seat,v.board,bank=False)
                 if m.kind in STAGES)


def menu(bot,v,anchor,i,seen):
    if (v.phase!="main" or v.offer is not None or max(v.scores)>=9
        or anchor.kind not in NONPOINT or anchor not in v.actions):
        return {}
    root=core.initial(v)
    scores={m:bot.score(v,m) for m in v.actions if m.kind in core.KINDS}
    if max(scores.values())>=100:
        return {}
    alts=[m for m in scores if m.kind!=anchor.kind and m.kind in NONPOINT
          and scores[m]>=scores[anchor]-7]
    if len(alts)<2:
        return {}
    p=v.seat
    na=root if anchor.kind=="end" else core.pay(v,root,anchor)
    sa=core.signature(v,anchor,root)
    if sa[0]>=10:
        return {}
    first=max(alts,key=lambda m:(scores[m],m.kind,m.args))
    base=set(available_points(v,root))
    def routes(m):
        if m.kind=="end":
            return ()
        n=core.pay(v,root,m)
        if core.score(n,p)>=10:
            return ()
        return available_points(v,n)
    existing=routes(first)
    cand={}
    for m in alts:
        if m==first:
            continue
        points=routes(m)
        for target in points:
            stage=target.kind
            fam="retains" if target in base else "opens"
            cell=stage+":"+fam
            # Hold the point class fixed: a different exact vertex of the
            # same type is not enough when the score proposal funds that type.
            if cell in seen or any(t.kind==stage for t in existing):
                continue
            sig=core.signature(v,m,root)
            stage_count=sum(t.kind==stage for t in points)
            key=(stage_count,scores[m],m.kind,m.args,target.args)
            cand[cell]=max(cand.get(cell,(key,m,target,sig)),(key,m,target,sig),key=lambda z:z[0])
    packed=lambda x: [x.kind,list(x.args)]
    def features(b,sig):
        return [v.turn/100,v.scores[p]/10,max(v.scores)/10,sa[1],sum(v.hand)/12,
                *[x-y for x,y in zip(sig,sa,strict=True)],
                *[int(b.kind==k)-int(anchor.kind==k) for k in core.KINDS],
                (scores[b]-scores[anchor])/10]
    sf=core.signature(v,first,root)
    return {cell:dict(step=i,turn=v.turn,stage=cell.split(":")[0],family=cell.split(":")[1],
                      actions=[packed(anchor),packed(first),packed(m)],target=packed(target),
                      x=[features(first,sf),features(m,sig)])
            for cell,(_,m,target,sig) in cand.items()}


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
    moves=[Action(k,tuple(args)) for k,args in p["actions"]]
    mask=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(mask*16,mask*16+n))
    outcomes=[[branch(s,m,z,r["seat"]) for m in moves] for z in tapes]
    return {**r,"position":{**p,"tapes":tapes,"rollouts":outcomes}}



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
            a,b=[j if predict(model[k],p["x"][j-1])>=MARGIN else 0 for j,k in enumerate(HEADS,1)]
            c["score_edits"]+=bool(a); c["route_edits"]+=bool(b)
            c["disagreement"]+=a!=b
            c["positions"]+=1
            for i,t in enumerate(p["rollouts"]):
                for k,j in dict(anchor=0,always_score=1,always_route=2,score=a,route=b).items():
                    c[k]+=t[j][0]
                c["pairs"]+=1
                c["route_first" if i<len(p["rollouts"])//2 else "route_second"]+=t[b][0]-t[0][0]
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
                report["decision"]=f"{fold}: insufficient point-route menu coverage"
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
                report["gate"]=all(d["route_edits"]>=6 and d["disagreement"]>=6 and
                                   d["route"]>=max(d[k] for k in ("anchor","always_score","always_route","score"))+2 and
                                   min(d["route_first"],d["route_second"])>=0 for d in totals)
                report["decision"]="Advance to prospective full-game test" if report["gate"] else "Point-preserving proposals did not clear paired gate"
    save(a.output,report)


if __name__=="__main__":
    main()
