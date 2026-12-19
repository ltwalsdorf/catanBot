"""Three-way matched games: literal move versus own and advisor exact alternatives."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
import json

from simulator import Action,bank_rate
from planning_certified_finish import initial
from train_expert_disagreement import fit,locked,predict
from train_planning_v2 import save
import train_policy_vote_rank as prior

core=prior.core
SEED=39947000
TAPES={"fit":4,"hold":6}
FLOOR={"fit":12,"hold":8}
CAP={"fit":22,"hold":18}
MARGIN=.035


def options(bot,v,a,b):
    if b not in v.actions or b.kind not in ("bank","road") or a.kind==b.kind:
        return None
    rate=lambda m: bank_rate(v.board.ports,v.buildings,v.seat,m.args[0])
    same=[m for m in v.actions if m.kind==b.kind and (m.kind!="bank" or rate(m)==rate(b))]
    c=max(same,key=lambda m:(bot.score(v,m),m.args))
    return c if c!=b else None


def capture(bot,teachers,v,a,i):
    if (v.phase!="main" or v.offer is not None or max(v.scores)>=9
        or not 3<=v.scores[v.seat]<=7 or a.kind not in ("bank","road","buy","end")
        or a not in v.actions or any(m.kind in ("city","settlement") for m in v.actions)):
        return None
    economic=[m for m in v.actions if m.kind in core.KINDS]
    if not any(m.kind in ("bank","road") and m.kind!=a.kind for m in economic):
        return None
    if max(bot.score(v,m) for m in economic)>=100:
        return None
    candidates=[]
    for idx,t in enumerate(teachers):
        side=deepcopy(t)
        b=side.choose(v)
        if locked(side):
            continue
        c=options(bot,v,a,b)
        if c is not None:
            candidates.append((idx,c,b))
    if not candidates:
        return None
    # Independent fixed order, alternating preference by seat and turn.
    idx,c,b=min(candidates,key=lambda z: (z[0]-(v.seat+v.turn)%2)%2)
    root=initial(v)
    r,s,t=[core.signature(v,m,root) for m in (a,c,b)]
    if max(r[0],s[0],t[0])>=10:
        return None
    x=[v.turn/100,v.scores[v.seat]/10,max(v.scores)/10,sum(v.hand)/12,
       int(b.kind=="bank"),float(idx),(bot.score(v,b)-bot.score(v,c))/10,
       *[y-x for x,y in zip(s,t,strict=True)]]
    cost=bank_rate(v.board.ports,v.buildings,v.seat,b.args[0]) if b.kind=="bank" else 2
    return dict(step=i,turn=v.turn,advisor=idx,cost=cost,actions=[core.packed(m) for m in (a,c,b)],x=x)


def trace(r,target=None):
    sim,teachers=prior.make(*(r[k] for k in ("seed","order","seat","strict")))
    for i in range(20000):
        if sim.game.winner is not None:
            break
        bot,v=sim.decision()
        before=locked(bot)
        a=bot.choose(v)
        if v.seat==r["seat"] and not before and not locked(bot):
            p=capture(bot,teachers,v,a,i)
            if p is not None:
                if target is not None and p!=target:
                    raise ValueError("Advisor fork did not replay")
                return p,sim
        prior.advance_all(sim,teachers,r["seat"],a)
    if target is not None or sim.game.winner is None:
        raise ValueError("Incomplete trajectory")
    return None,sim


def census(args):
    r=dict(zip(("seed","order","seat","strict"),args,strict=True))
    p,_=trace(r)
    return {**r,"position":p}


def schedule(rows,fold):
    counts,chosen={},[]
    for b in (False,True):
        q=[r for r in rows if r["strict"]==b and r["position"] is not None]
        count=len(q)
        q.sort(key=lambda r:sha256(f'{r["seed"]}/{r["seat"]}/{b}'.encode()).digest())
        dims=[Counter() for _ in range(3)]
        def fields(r):
            return r["seed"],r["seat"],r["order"]
        k=0
        while q and k<CAP[fold]:
            r=min(q,key=lambda r:tuple(d[x] for d,x in zip(dims,fields(r),strict=True)))
            q.remove(r)
            chosen.append(r)
            for d,x in zip(dims,fields(r),strict=True):
                d[x]+=1
            k+=1
        counts[str(int(b))]=dict(positions=count,selected=k,boards=len(dims[0]))
    return counts,chosen if all(g["boards"]>=FLOOR[fold] for g in counts.values()) else []


def label(args):
    r,n=args
    p,s=trace(r,r["position"])
    ms=[Action(k,tuple(x)) for k,x in p["actions"]]
    off=((r["seed"]*8+r["seat"]*2+int(r["strict"]))*20000+p["step"])*16
    keys=list(range(off,off+n))
    ys=[[prior.branch(s,a,k,r["seat"]) for a in ms] for k in keys]
    return {**r,"position":{**p,"keys":keys,"outcomes":ys}}


def train(rows):
    return fit([{"position":{"x":r["position"]["x"],"rollouts":[y[1:] for y in r["position"]["outcomes"]]}}
                for r in rows])


def stats(rows,model):
    out={}
    for b in (False,True):
        counts=Counter()
        splits=[Counter(),Counter()]
        menus=Counter()
        for r in rows:
            if r["strict"]!=b:
                continue
            p=r["position"]
            j=2 if predict(model,p["x"])>=MARGIN else 1
            menus.update(total=1,edit=int(j==2))
            menus[p["actions"][2][0]]+=1
            for i,y in enumerate(p["outcomes"]):
                current=dict(n=1,anchor=y[0][0],own=y[1][0],advisor=y[2][0],learned=y[j][0])
                counts.update(current)
                splits[int(i>=len(p["outcomes"])//2)].update(current)
        out[str(int(b))]=dict(wins=counts,menus=menus,splits=splits)
    return out


def ready(out):
    return all(g["menus"]["edit"]>=5 and g["wins"]["learned"]>max(g["wins"][k] for k in ("anchor","own","advisor"))
               and all(s["learned"]>=max(s["anchor"],s["own"]) for s in g["splits"]) for g in out.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--boards",type=int,default=72)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--seed",type=int,default=SEED)
    a=p.parse_args()
    if not 0<a.boards<2000 or a.boards%6:
        p.error("Require disjoint balanced order blocks")
    docs=Path("docs")
    cat={k["id"]:k for k in json.loads((docs/"bots.json").read_text())}
    champ,graph,old=[(docs/cat[k]["path"]).read_bytes() for k in (prior.CONTROL,"graph-imitation",prior.TEACHER)]
    if sha256(champ).hexdigest()!=prior.PIN:
        raise ValueError("Wrong incumbent")
    r=dict(seed=a.seed,boards=a.boards,tapes=TAPES,hashes={},gate={},passed=False,
           base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
           sources={k:sha256(v).hexdigest() for k,v in dict(champion=champ,graph=graph,teacher=old,
                  job=Path(__file__).read_bytes(),simulator=Path("simulator.py").read_bytes()).items()})
    def raw(k,d):
        r["hashes"][k]=core.write_raw(a.output.with_suffix(f".{k}.json.gz"),d)
    model=None
    with ProcessPoolExecutor(a.workers,initializer=prior.base.start,
                             initargs=(str(docs/"runtime"),json.loads(champ),graph,json.loads(old))) as pool:
        for fold,off in (("fit",0),("hold",2000)):
            jobs=[(a.seed+off+i,i%6,s,b) for i in range(a.boards) for b in (False,True) for s in range(4)]
            audit=list(pool.map(census,jobs,chunksize=3))
            raw(fold+".census",audit)
            cnt,rows=schedule(audit,fold)
            r["gate"][fold]=cnt
            print(fold,cnt,flush=True)
            if not rows or (fold=="hold" and model is None):
                continue
            labelled=list(pool.map(label,((z,TAPES[fold]) for z in rows)))
            raw(fold,labelled)
            if fold=="fit":
                model=train(labelled)
                f=a.output.with_suffix(".model.json")
                save(f,model)
                r["model_sha256"]=sha256(f.read_bytes()).hexdigest()
                print("frozen",r["model_sha256"],flush=True)
            else:
                r["hold"]=stats(labelled,model)
                r["passed"]=ready(r["hold"])
    save(a.output,r)
    print("done",r["passed"],flush=True)


if __name__=="__main__":
    main()
