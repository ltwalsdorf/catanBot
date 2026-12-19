"""Rank equal-rate bank tenders for the same incoming resource."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from copy import deepcopy
from pathlib import Path
from subprocess import check_output
import json

from planning_economy_beam import access
from planning_v2 import production
from planning_certified_finish import initial
from simulator import Action,COSTS,available_road_sites,bank_rate
from train_coverage_first_rank import source,write_raw
from train_expert_disagreement import fit,locked,predict
from train_planning_v2 import save
from train_recent_pooled_economic_rank import memory,dice,sampled_future
from train_project_menu_rank import min_deficit,pay,rates
import train_policy_vote_rank as prior
import train_exact_advisor_rank as sampling

SEED=40147000
TAPES=dict(fit=4,hold=6)
MARGIN=.035


GOALS=("city","settlement","road","buy")


def live_goals(v):
    j=v.seat
    b,r=v.buildings,v.roads
    return ((j,1) in b and b.count((j,2))<4, bool(access(b,r,j)),
            bool(available_road_sites(b,r,j)),v.development_remaining>0)


def funded(hand,live):
    return tuple(bool(on and min_deficit(hand,COSTS[k])==0) for k,on in zip(GOALS,live,strict=True))


def projected(v,s,live):
    # Exact one-roll funding under unchanged production/bank ledger; no board
    # motion, trade, robber theft or seven-discard is imputed at this stage.
    sums=[0]*len(GOALS)
    any_funded=0
    for w,gain,_ in rates(v,s):
        x=funded(tuple(a+b for a,b in zip(s.hand,gain,strict=True)),live)
        any_funded+=w*any(x)
        for i,on in enumerate(x):
            sums[i]+=w*on
    return [x/36 for x in [*sums,any_funded]]


def matched(v,a):
    j=v.seat
    rate=bank_rate(v.board.ports,v.buildings,j,a.args[0])
    return rate,[m for m in v.actions if m.kind=="bank" and m!=a and m.args[1]==a.args[1]
                 and bank_rate(v.board.ports,v.buildings,j,m.args[0])==rate]


def capture(bot,v,a,step):
    j=v.seat
    if (v.phase!="main" or v.offer is not None or a.kind!="bank" or max(v.scores)>=9
            or not 3<=v.scores[j]<=7 or a not in v.actions
            or any(m.kind in ("city","settlement") for m in v.actions)):
        return None
    price,moves=matched(v,a)
    if not moves or any(bot.score(v,m)>=100 for m in v.actions):
        return None
    root=initial(v)
    s=pay(v,root,a)
    live=live_goals(v)
    points=funded(s.hand,live)[:2]
    alternatives=[]
    for b in moves:
        t=pay(v,root,b)
        if funded(t.hand,live)[:2]==points:
            alternatives.append((b,t))
    if not alternatives:
        return None
    b,t=max(alternatives,key=lambda pair:(bot.score(v,pair[0]),pair[0].args))
    prod=production(v.board,v.buildings,v.robber)[j]
    d=[(min_deficit(t.hand,COSTS[k])-min_deficit(s.hand,COSTS[k]))/3 if ok else 0.
       for k,ok in zip(GOALS,live,strict=True)]
    x=[v.turn/80,v.scores[j]/10,sum(s.hand)/12,price/4,
       (bot.score(v,b)-bot.score(v,a))/10, prod[b.args[0]]-prod[a.args[0]],*d]
    more=[b-a for a,b in zip(projected(v,s,live),projected(v,t,live),strict=True)]
    return dict(step=step,turn=v.turn,price=price,actions=[prior.core.packed(m) for m in (a,b)],
                x=x,extra=more,point_funding=list(points))


def branch(sim,a,k,seat):
    s=deepcopy(sim,memory(sim))
    g=s.game
    start=g.turn
    g.dice=dice(k^0x326D59)
    sampled_future(g,k^0x326D3A)
    g.validate(a)
    s.advance(a)
    observation=None
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),g.turn,observation]
        bot,v=s.decision()
        if observation is None and v.seat==seat and v.turn>start and v.phase=="main" and v.offer is None:
            observation=list(map(int,funded(v.hand,live_goals(v))))
        s.advance(bot.choose(v))
    raise ValueError("Unfinished branch")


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
                    raise ValueError("Bank fork did not replay")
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
    return p["x"]+(p["extra"] if mode=="forecast" else [])


def train(rows):
    return {m:fit([{"position":{**r["position"],"x":vector(r["position"],m)}} for r in rows])
            for m in ("direct","forecast")}


def stats(rows,models):
    out={}
    for b in (False,True):
        totals=Counter()
        splits=[Counter(),Counter()]
        edits=Counter()
        observed=Counter()
        for r in (z for z in rows if z["strict"]==b):
            p=r["position"]
            picked=dict(anchor=0,alternate=1)
            picked.update({k:int(predict(v,vector(p,k))>=MARGIN) for k,v in models.items()})
            edits.update(picked)
            edits["different"]+=picked["direct"]!=picked["forecast"]
            for i,y in enumerate(p["rollouts"]):
                x=dict(n=1,**{k:y[j][0] for k,j in picked.items()})
                if all(t[2] is not None for t in y):
                    observed.update(n=1)
                    for key,j in picked.items():
                        observed[key+"_goal_count"]+=sum(y[j][2])
                        observed[key+"_point_count"]+=sum(y[j][2][:2])
                totals.update(x)
                splits[int(i>=len(p["rollouts"])//2)].update(x)
        out[str(int(b))]=dict(wins=totals,edits=edits,splits=splits,next_main=observed)
    return out


def ready(out):
    return all(g["edits"]["forecast"]>=6 and g["edits"]["different"]>=4
               and g["wins"]["forecast"]>max(g["wins"][k] for k in ("anchor","direct","alternate"))
               and all(s["forecast"]>=max(s["anchor"],s["direct"]) for s in g["splits"]) for g in out.values())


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
