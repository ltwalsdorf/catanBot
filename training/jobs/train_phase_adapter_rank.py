"""Test a shared legal-action ranker with small score-stage adapters."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np
from simulator import Action
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_coverage_first_rank as core

SEED=43347000
BOARDS=84
QUOTA={"fit":8,"hold":6}
TAPES={"fit":4,"hold":6}
KEYS=("seed","order","seat","strict")
STAGES=("early","middle","late")
FAMILIES=("paid","wait")
HEADS=("shared","offset","adapter","local")
MARGIN=.04


def phase(scores,p):
    if max(scores)>=7:
        return "late"
    if scores[p]<4 and max(scores)<6:
        return "early"
    return "middle"


def menu(bot,v,a,i,seen):
    if v.phase!="main" or v.offer is not None or max(v.scores)>=9 or a.kind not in core.KINDS:
        return {}
    legal=[m for m in v.actions if m.kind in core.KINDS]
    if a not in legal or len({m.kind for m in legal})<2:
        return {}
    st=phase(v.scores,v.seat)
    wanted={f for f in FAMILIES if st+":"+f not in seen}
    if not wanted:
        return {}
    values={m:bot.score(v,m) for m in legal}
    if max(values.values())>=100:
        return {}
    root=core.initial(v)
    av=core.signature(v,a,root)
    if av[0]>=10:
        return {}
    choices={}
    for b in legal:
        if b.kind==a.kind or values[b]<values[a]-7:
            continue
        fam="wait" if "end" in (b.kind,a.kind) else "paid"
        if fam not in wanted:
            continue
        bv=core.signature(v,b,root)
        if bv[0]>=10 or av==bv:
            continue
        x=[v.turn/100,v.scores[v.seat]/10,max(s for j,s in enumerate(v.scores) if j!=v.seat)/10,
           av[1],sum(v.hand)/12,*[u-w for u,w in zip(bv,av,strict=True)],
           *[int(b.kind==k)-int(a.kind==k) for k in core.KINDS],(values[b]-values[a])/10]
        key=st+":"+fam
        priority=(values[b],b.kind,b.args)
        if key not in choices or priority>choices[key][0]:
            choices[key]=(priority,dict(step=i,turn=v.turn,stage=st,family=fam,direction=a.kind+">"+b.kind,
                                        actions=[core.packed(a),core.packed(b)],x=x))
    return {k:v[1] for k,v in choices.items()}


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


def design(p,center,scale,head):
    x=(np.asarray(p["x"])-center)/scale
    stage=STAGES.index(p["stage"])
    flags=np.eye(len(STAGES))[stage]
    if head=="offset":
        return np.r_[1.,x,flags]
    if head=="adapter":
        return np.r_[1.,x,flags,np.outer(flags,x).ravel()]
    return np.r_[1.,x]


def target(p):
    return np.mean([b[0]-a[0] for a,b in p["rollouts"]])


def fit_models(rows):
    pp=[r["position"] for r in rows]
    x=np.asarray([p["x"] for p in pp])
    center=np.mean(x,axis=0)
    scale=np.maximum(.1,np.std(x,axis=0))
    models={}
    for h in ("shared","offset","adapter",*STAGES):
        sample=[p for p in pp if h not in STAGES or p["stage"]==h]
        a=np.asarray([design(p,center,scale,h) for p in sample])
        y=np.asarray([target(p) for p in sample])
        m=a.shape[1]
        penalty=np.full(m,.35)
        penalty[0]=.0875
        if h=="offset":
            penalty[-len(STAGES):]=.7
        if h=="adapter":
            penalty[1+len(center):]=1.4
        w=np.linalg.solve(a.T@a/len(a)+np.diag(penalty),a.T@y/len(a))
        models[h]=w.tolist()
    return dict(center=center.tolist(),scale=scale.tolist(),weights=models)


def score(p,model,k):
    head=p["stage"] if k=="local" else k
    return float(design(p,model["center"],model["scale"],head)@model["weights"][head])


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
                d["adapter_vs_shared"]+=use["adapter"]!=use["shared"]
                d["adapter_vs_offset"]+=use["adapter"]!=use["offset"]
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
                report["decision"]=f"{fold}: insufficient balanced independent stage support"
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
                report["gate"]=all(d["adapter_vs_shared"]>=6 and d["adapter_vs_offset"]>=6 and
                                   d["adapter"]>=max(d[k] for k in ("anchor","always","shared","offset","local"))+2 and
                                   min(d["adapter_first"],d["adapter_second"])>=0 for d in totals)
                report["decision"]="Advance to prospective full-game test" if report["gate"] else "Phase adapters did not reliably improve wins"
    save(a.output,report)


if __name__=="__main__":
    main()
