"""At a natural End, compare score-first and resource-reserve spend proposals."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from simulator import Action
from train_expert_disagreement import fit, locked, predict
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_wait_shortlist_coverage as lab

core=lab.core
SEED=44447000
BOARDS={"fit":90,"hold":90}
N={"fit":18,"hold":14}
TAPES={"fit":6,"hold":8}
KEYS=lab.KEYS
HEADS=("score","reserve")
MARGIN=.04


def reserve(hand):
    # Additional copies beyond two do not increase flexible inventory.
    return sum(min(2,n) for n in hand)-max(0,sum(hand)-7)


def proposals(v,bot,a,i):
    if v.phase!="main" or v.offer is not None or a.kind!="end" or max(v.scores)>=9:
        return None
    legal=[b for b in v.actions if b.kind in core.KINDS and b.kind!="end"]
    if len({b.kind for b in legal})<2:
        return None
    end=bot.score(v,a)
    scores={b:bot.score(v,b) for b in legal}
    if max([end,*scores.values()])>=100:
        return None
    root=core.initial(v)
    av=core.signature(v,a,root)
    stage=lab.prior.phase(v.scores,v.seat)
    def features(b,node):
        bv=core.signature(v,b,root)
        return [v.turn/100,v.scores[v.seat]/10,max(s for j,s in enumerate(v.scores) if j!=v.seat)/10,
                av[1],sum(v.hand)/12,*[w-u for u,w in zip(av,bv,strict=True)],
                *[int(b.kind==k)-int(k=="end") for k in core.KINDS],
                (scores[b]-end)/10,(reserve(node.hand)-reserve(root.hand))/8]
    if av[0]>=10:
        return None
    options=[]
    for b in legal:
        if scores[b]<end-7:
            continue
        bv=core.signature(v,b,root)
        if bv==av or bv[0]>=10:
            continue
        node=core.pay(v,root,b)
        options.append((b,node,reserve(node.hand)))
    if not options:
        return None
    best=max(options,key=lambda x:(scores[x[0]],x[0].kind,x[0].args))
    others=[x for x in options if x[0].kind!=best[0].kind and x[2]>best[2]]
    if not others:
        return None
    alt=max(others,key=lambda x:(x[2],scores[x[0]],x[0].kind,x[0].args))
    return dict(step=i,turn=v.turn,stage=stage,moves=[core.packed(a),core.packed(best[0]),core.packed(alt[0])],
                reserve=[reserve(root.hand),best[2],alt[2]],
                features=[features(b,node) for b,node,_ in (best,alt)])


def census(keys):
    s=core.source(*keys)
    for i in range(20000):
        if s.game.winner is not None:
            return dict(zip(KEYS,keys,strict=True),position=None)
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and not guard and not locked(bot):
            p=proposals(v,bot,a,i)
            if p is not None:
                return dict(zip(KEYS,keys,strict=True),position=p)
        s.advance(a)
    raise ValueError("Unfinished source")


def select(rows,fold):
    chosen=[]
    for strict in (False,True):
        pool=[r for r in rows if r["strict"]==strict and r["position"]]
        used=set()
        seen=Counter()
        for _ in range(N[fold]):
            remaining=[r for r in pool if r["seed"] not in used]
            if not remaining:
                return []
            r=min(remaining,key=lambda q:(seen["seat",q["seat"]]+seen["order",q["order"]]+
                  seen["stage",q["position"]["stage"]],
                  sha256(f'{q["seed"]}/{q["seat"]}'.encode()).digest()))
            chosen.append(r)
            used.add(r["seed"])
            seen.update([("seat",r["seat"]),("order",r["order"]),("stage",r["position"]["stage"])])
    return chosen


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
    if v.seat!=r["seat"] or guard or locked(bot) or proposals(v,bot,a,i)!=p:
        raise ValueError("Matched End proposal failed replay")
    arms=[Action(key,tuple(args)) for key,args in p["moves"]]
    if any(b not in v.actions for b in arms):
        raise ValueError("Invalid candidate")
    mask=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(mask*16,mask*16+n))
    outcomes=[[branch(s,b,z,r["seat"]) for b in arms] for z in tapes]
    return {**r,"position":{**p,"tapes":tapes,"rollouts":outcomes}}


def train(rows):
    return {key:fit([{"position":{"x":r["position"]["features"][j],
              "rollouts":[[z[0],z[j+1]] for z in r["position"]["rollouts"]]}} for r in rows])
            for j,key in enumerate(HEADS)}


def choice(p,model,j):
    return int(predict(model[HEADS[j]],p["features"][j])>=MARGIN)*(j+1)


def metrics(rows,model):
    out={}
    for b in (False,True):
        c=Counter()
        for r in rows:
            if r["strict"]!=b:
                continue
            p=r["position"]
            picks=[choice(p,model,j) for j in range(2)]
            c["menus"]+=1
            c["disagree"]+=picks[0]!=picks[1]
            for j,k in enumerate(HEADS):
                c[k+"_edits"]+=bool(picks[j])
            for i,z in enumerate(p["rollouts"]):
                c["pairs"]+=1
                for j,k in enumerate(("end","always_score","always_reserve")):
                    c[k]+=z[j][0]
                for k,j in zip(HEADS,picks,strict=True):
                    c[k]+=z[j][0]
                    c[k+("_first" if i<len(p["rollouts"])//2 else "_second")]+=z[j][0]-z[0][0]
        out[str(int(b))]=dict(c)
    return out


def passes(held):
    return all(d["reserve_edits"]>=6 and d["disagree"]>=6 and
               d["reserve"]>=max(d[k] for k in ("end","score","always_score","always_reserve"))+2 and
               min(d["reserve_first"],d["reserve_second"])>=0 for d in held.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    d=Path("docs")
    cat={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    config,graph=[(d/cat[k]["path"]).read_bytes() for k in (core.CONTROL,"graph-imitation")]
    if sha256(config).hexdigest()!=core.PIN:
        raise ValueError("Wrong incumbent")
    report=dict(seed=SEED,boards=BOARDS,quotas=N,tapes=TAPES,files={},coverage={},gate=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins={k:sha256(b).hexdigest() for k,b in dict(champion=config,graph=graph,
                    simulator=Path("simulator.py").read_bytes(),job=Path(__file__).read_bytes()).items()})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,
                             initargs=(str(d/"runtime"),json.loads(config),graph)) as pool:
        for fold,off in (("fit",0),("hold",2000)):
            jobs=[(SEED+off+i,i%6,p,b) for i in range(BOARDS[fold]) for p in range(4) for b in (False,True)]
            rows=list(pool.map(census,jobs,chunksize=2))
            report["files"][fold+"_census"]=core.write_raw(a.output.with_suffix(f".{fold}-census.json.gz"),rows)
            report["coverage"][fold]={str(int(b)):dict(
                games=sum(r["position"] is not None for r in rows if r["strict"]==b),
                boards=len({r["seed"] for r in rows if r["strict"]==b and r["position"]}))
                for b in (False,True)}
            chosen=select(rows,fold)
            print(fold,report["coverage"][fold],"selected",len(chosen),flush=True)
            if not chosen:
                report["decision"]=f"{fold}: too few independent reserve alternatives"
                break
            labels=list(pool.map(label,((r,TAPES[fold]) for r in chosen),chunksize=1))
            report["files"][fold+"_labels"]=core.write_raw(a.output.with_suffix(f".{fold}-labels.json.gz"),labels)
            if fold=="fit":
                model=train(labels)
                path=a.output.with_suffix(".model.json")
                save(path,model)
                report["files"]["model"]=sha256(path.read_bytes()).hexdigest()
            report[fold]=metrics(labels,model)
            print(fold,report[fold],flush=True)
            if fold=="hold":
                report["gate"]=passes(report[fold])
                report["decision"]="Advance to prospective full-game test" if report["gate"] else "Reserve alternatives did not clear paired gate"
    save(a.output,report)


if __name__=="__main__":
    main()
