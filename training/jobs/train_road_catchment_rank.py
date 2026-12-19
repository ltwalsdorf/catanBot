"""Rank paid road alternatives by their one-more-road settlement catchment."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
import json

from planning_economy_beam import access
from planning_v2 import production
from simulator import Action,COSTS,available_road_sites,longest_road
from train_coverage_first_rank import source,write_raw
from train_expert_disagreement import fit,locked,predict
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_policy_vote_rank as prior
import train_exact_advisor_rank as sampling

SEED=40047000
TAPES=dict(fit=4,hold=6)
MARGIN=.035


def after(roads,e,j):
    r=list(roads)
    r[e]=j
    return tuple(r)


def reach(buildings,roads,j):
    now=set(access(buildings,roads,j))
    later=set()
    paths=0
    for e in available_road_sites(buildings,roads,j):
        fresh=set(access(buildings,after(roads,e,j),j))-now
        if fresh:
            paths+=1
            later.update(fresh)
    return now,later,paths


def catchment(v,m,old):
    j=v.seat
    road=after(v.roads,m.args[0],j)
    now,later,paths=reach(v.buildings,road,j)
    # Later excludes currently accessible sites and each terminal vertex counts once.
    return (now-old,later,paths,longest_road(v.buildings,road,j))


def profile(v,sites):
    base=production(v.board,v.buildings,v.robber)[v.seat]
    output=[]
    resources=set()
    for q in sorted(sites):
        b=list(v.buildings)
        b[q]=(v.seat,1)
        p=production(v.board,tuple(b),v.robber)[v.seat]
        d=[y-x for x,y in zip(base,p,strict=True)]
        output.append(sum(d))
        resources.update(i for i,x in enumerate(d) if x>1e-10)
    return [len(sites),max(output,default=0.),len(resources)]


def capture(bot,v,a,step):
    j=v.seat
    if (v.phase!="main" or v.offer is not None or a.kind!="road" or max(v.scores)>=9
            or not 3<=v.scores[j]<=7 or a not in v.actions
            or any(m.kind in ("city","settlement") for m in v.actions)):
        return None
    legal=[m for m in v.actions if m.kind=="road"]
    if len(legal)<2 or any(bot.score(v,m)>=100 for m in v.actions):
        return None
    old=set(access(v.buildings,v.roads,j))
    r=catchment(v,a,old)
    if r[3]>=5:
        return None
    # Match road length rather than attribute award pressure to settlement reach.
    alt=[]
    for b in legal:
        if b==a:
            continue
        q=catchment(v,b,old)
        if q[3]==r[3] and (q[0] or q[1] or r[0] or r[1]) and q[:2]!=r[:2]:
            alt.append((b,q))
    if not alt:
        return None
    b,q=max(alt,key=lambda z:(bot.score(v,z[0]),z[0].args))
    delta=lambda x,y:[b-a for a,b in zip(x,y,strict=True)]
    hand=[h-c for h,c in zip(v.hand,COSTS["road"],strict=True)]
    x=[v.turn/80,v.scores[j]/10,sum(hand)/12,(bot.score(v,b)-bot.score(v,a))/10,
       sum(max(0,h-k) for h,k in zip(COSTS["settlement"],hand,strict=True))/4,
       *delta(profile(v,r[0]),profile(v,q[0]))]
    extra=[*delta(profile(v,r[1]),profile(v,q[1])),q[2]-r[2]]
    return dict(step=step,turn=v.turn,actions=[prior.core.packed(m) for m in (a,b)],x=x,extra=extra,
                paths=[sorted(r[1]),sorted(q[1])],
                direct=[sorted(r[0]),sorted(q[0])],length=r[3])


def trace(r,target=None):
    s=source(*(r[k] for k in ("seed","order","seat","strict")))
    for step in range(20000):
        if s.game.winner is not None:
            break
        bot,v=s.decision()
        was=locked(bot)
        a=bot.choose(v)
        if v.seat==r["seat"] and not was and not locked(bot):
            m=capture(bot,v,a,step)
            if m:
                if target is not None and m!=target:
                    raise ValueError("Road fork did not replay")
                return m,s
        s.advance(a)
    if target is not None or s.game.winner is None:
        raise ValueError("Unfinished scan")
    return None,s


def collect(args):
    r=dict(zip(("seed","order","seat","strict"),args,strict=True))
    p,_=trace(r)
    return {**r,"position":p}


def label(args):
    r,n=args
    p,s=trace(r,r["position"])
    actions=[Action(k,tuple(x)) for k,x in p["actions"]]
    off=((r["seed"]*8+r["seat"]*2+int(r["strict"]))*20000+p["step"])*16
    keys=list(range(off,off+n))
    return {**r,"position":{**p,"keys":keys,"rollouts":[[branch(s,a,k,r["seat"]) for a in actions] for k in keys]}}


def vector(p,mode):
    return p["x"]+(p["extra"] if mode=="catchment" else [])


def train(rows):
    return {m:fit([{"position":{**r["position"],"x":vector(r["position"],m)}} for r in rows])
            for m in ("direct","catchment")}


def stats(rows,models):
    out={}
    for b in (False,True):
        totals=Counter()
        splits=[Counter(),Counter()]
        edits=Counter()
        for r in (z for z in rows if z["strict"]==b):
            p=r["position"]
            picked=dict(anchor=0,alternate=1)
            picked.update({k:int(predict(v,vector(p,k))>=MARGIN) for k,v in models.items()})
            edits.update(picked)
            edits["different"]+=picked["direct"]!=picked["catchment"]
            for i,y in enumerate(p["rollouts"]):
                x=dict(n=1,**{k:y[j][0] for k,j in picked.items()})
                totals.update(x)
                splits[int(i>=len(p["rollouts"])//2)].update(x)
        out[str(int(b))]=dict(wins=totals,edits=edits,splits=splits)
    return out


def ready(out):
    return all(g["edits"]["catchment"]>=6 and g["edits"]["different"]>=4
               and g["wins"]["catchment"]>max(g["wins"][k] for k in ("anchor","direct","alternate"))
               and all(s["catchment"]>=max(s["anchor"],s["direct"]) for s in g["splits"]) for g in out.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--boards",type=int,default=72)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<2000 or a.boards%6:
        p.error("Use disjoint complete order blocks")
    docs=Path("docs")
    cat={k["id"]:k for k in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=prior.PIN:
        raise ValueError("Wrong champion")
    report=dict(seed=a.seed,boards=a.boards,tapes=TAPES,gate={},hashes={},passed=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins={k:sha256(v).hexdigest() for k,v in dict(champion=champ,graph=graph,
                      job=Path(__file__).read_bytes(),simulator=Path("simulator.py").read_bytes()).items()})
    def raw(k,rows):
        report["hashes"][k]=write_raw(a.output.with_suffix(f".{k}.json.gz"),rows)
    model=None
    with ProcessPoolExecutor(a.workers,initializer=prior.base.init,
                             initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for f,off in (("fit",0),("hold",2000)):
            jobs=[(a.seed+off+i,i%6,s,b) for i in range(a.boards) for b in (False,True) for s in range(4)]
            census=list(pool.map(collect,jobs,chunksize=3))
            raw(f+".census",census)
            counts,rows=sampling.schedule(census,f)
            report["gate"][f]=counts
            print(f,counts,flush=True)
            if not rows or (f=="hold" and model is None):
                continue
            labels=list(pool.map(label,((r,TAPES[f]) for r in rows)))
            raw(f,labels)
            if f=="fit":
                model=train(labels)
                path=a.output.with_suffix(".model.json")
                save(path,model)
                report["model_sha256"]=sha256(path.read_bytes()).hexdigest()
                print("frozen",report["model_sha256"],flush=True)
            else:
                report["hold"]=stats(labels,model)
                report["passed"]=ready(report["hold"])
    save(a.output,report)
    print(report.get("hold",{}),report["passed"],flush=True)


if __name__=="__main__":
    main()
