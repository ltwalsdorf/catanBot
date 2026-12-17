"""Rank an immediate build against a new reachable scoring site with real opportunity cost."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from board import TOUCHES
from planning_economy_beam import access
from train_project_menu_rank import rates
from simulator import Action
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from collect_future_world_teacher import sampled_future
from collect_search_teacher import init
from diagnose_dice_variance import dice
from fit_dense_value import CONTROL,PIN
from run import Simulation
from simulator import COSTS,covers
from planning_certified_finish import initial,steps,score
from train_project_menu_rank import pay
import train_discard_horizon as core
from train_expert_disagreement import candidates,fit,locked,outcomes,predict,vector,NAMES,TAPES,passes
from train_planning_v2 import save
import validate_strong as standard

GOALS=("city","settlement")
PAID=(*GOALS,"buy","road","bank")
SLOTS=("road",)


def eligible(v,a):
    return (v.phase=="main" and v.offer is None and a in v.actions and a.kind in GOALS
            and 3<=v.scores[v.seat]<=7 and max(v.scores)<9)


@lru_cache(maxsize=4096)
def funded(missing,payouts,rolls=4):
    """Exact four-roll chance in a frozen public payout proxy, not a game forecast."""
    counts={missing:1}
    for _ in range(rolls):
        next_counts=Counter()
        for need,n in counts.items():
            for w,pay0 in payouts:
                left=tuple(max(0,x-y) for x,y in zip(need,pay0,strict=True))
                next_counts[left]+=w*n
        counts=next_counts
    return counts.get((0,)*5,0)/(36**rolls)


def pips(v,site):
    return sum(6-abs(7-v.board.numbers[t]) for t in TOUCHES[site]
               if v.board.numbers[t] and t!=v.robber)


def propose(bot,v,a,target,slot):
    if not eligible(v,a) or a.kind!=target:
        return None
    if any(b.kind in PAID and bot.score(v,b)>=100 for b in v.actions):
        return None
    root=initial(v)
    existing=set(access(root.buildings,root.roads,v.seat))
    ranked=[]
    for road in v.actions:
        if road.kind!=slot:continue
        after=pay(v,root,road)
        if score(after,v.seat)>=10 or covers(after.hand,COSTS[a.kind]):
            continue
        new=set(access(after.buildings,after.roads,v.seat))-existing
        if not new:continue
        missing=tuple(max(0,c-h) for h,c in zip(after.hand,COSTS["settlement"],strict=True))
        if not 1<=sum(missing)<=2:continue
        prob=funded(missing,tuple((w,tuple(gain)) for w,gain,_ in rates(v,after)))
        if prob<.18:continue
        for site in new:
            if pips(v,site)<pips(v,a.args[0]):continue
            ranked.append((prob,pips(v,site),bot.score(v,road),road.args[0],site,road))
    if not ranked:return None
    prob,_,__,___,site,road=max(ranked,key=lambda x:x[:5])
    return road,prob,site


def branch(sim,memo,action,key,seat,build,other,site):
    s=deepcopy(sim,dict(memo))
    s.game.dice=dice(key^0x19CDDDA9C)
    sampled_future(s.game,key^0x346FF954F)
    cutoff=s.game.turn+8
    built=0
    first_turn=s.game.turn
    at_site=False
    follow=False
    for _ in range(20000):
        g=s.game
        if g.winner is not None:
            return [int(g.winner==seat),g.turn],built,int(at_site),int(follow)
        if g.turn<cutoff and g.actor==seat and action.kind in GOALS:
            built+=1
        if g.actor==seat and g.turn<cutoff and action==build:
            at_site=True
        if g.actor==seat and g.turn<cutoff and action==Action("settlement",(site,)):
            follow=True
        s.advance(action)
        if g.winner is None:
            b,v=s.decision()
            action=b.choose(v)
    raise RuntimeError("Unfinished terminal continuation")


def job(args):
    seed,i,seat,strict=args
    order=i%6
    goal=GOALS[(i//6+seat)%2]
    slot=SLOTS[0]
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,seat,standard.ORDERS[order],strict),
                   resource_observers=True)
    r=dict(seed=seed,seat=seat,strict=strict,order=order,goal=goal,slot=slot,position=None,eligible=0)
    for _ in range(20000):
        if sim.game.winner is not None: return r
        bot,v=sim.decision()
        prior=bool(getattr(bot,"cert_queue",()))
        a=bot.choose(v)
        b=None
        if (v.seat==seat and v.turn>=10 and not prior and not locked(bot) and eligible(v,a)
                and a.kind==goal and any(k.kind==slot for k in v.actions)):
            r["eligible"]+=1
            b=propose(bot,v,a,goal,slot)
        if not b:
            sim.advance(a)
            continue
        act,uplift,site=b
        memo={}
        for bot0 in sim.bots:
            model=getattr(getattr(bot0,"bot",bot0),"model",None)
            if model is not None: memo[id(model)]=model
        keys=[((seed*4+seat)*1024+v.turn)*16+t for t in range(TAPES)]
        both=[[branch(sim,memo,j,k,seat,a,act,site) for j in (a,act)] for k in keys]
        r["position"]=dict(turn=v.turn,actions=[[j.kind,j.args] for j in (a,act)],
            x=vector(bot,v,a,act),funding_probability=uplift,target_site=site,tapes=keys,
            rollouts=[[q[0] for q in t] for t in both],
            early_points=[[q[1] for q in t] for t in both],
            exact_site=[[q[2] for q in t] for t in both],new_site=[[q[3] for q in t] for t in both])
        return r
    raise RuntimeError("Source game did not end")


def summarize(rows,model):
    report={}
    for name,strict in (("ordinary",False),("strict",True)):
        g=[r for r in rows if r["strict"]==strict]
        pos=[r for r in g if r["position"]]
        o=outcomes(g,model)
        o.update(goal_support=dict(Counter(r["goal"] for r in pos)),
                 slot_support=dict(Counter(r["slot"] for r in pos)),
                 scheduled_goals=dict(Counter(r["goal"] for r in g)))
        for h,(lo,hi) in zip(o["halves"],((0,3),(3,6))):
            for field in ("early_points","exact_site","new_site"):
                h[field]=[sum(pair[j] for r in pos for pair in r["position"][field][lo:hi]) for j in range(2)]
        report[name]=o
    return report


def support(f,h):
    return (all(min(g["goal_support"].get(k,0) for k in GOALS)>=8 for g in f.values())
        and all(min(g["goal_support"].get(k,0) for k in GOALS)>=4 for g in h.values()))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seed",type=int,default=32847000)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--fit-boards",type=int,default=36)
    p.add_argument("--hold-boards",type=int,default=36)
    a=p.parse_args()
    if any(n<=0 or n>=1000 or n%12 for n in (a.fit_boards,a.hold_boards)):
        p.error("Use complete order × seat × construction rotations")
    docs=Path("docs")
    index={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    champ=(docs/index[CONTROL]["path"]).read_bytes()
    graph=(docs/index["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=PIN:raise ValueError("Wrong incumbent")
    meta=dict(champion=CONTROL,champion_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),
              simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
              base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
              seed=a.seed,fit=a.fit_boards,hold=a.hold_boards,tapes=TAPES)
    checkpoint=a.output.with_suffix(".partial.json")
    done={}
    if checkpoint.exists():
        old=json.loads(checkpoint.read_text())
        if old["meta"]!=meta:raise ValueError("Incompatible checkpoint")
        done={(r["seed"],r["seat"],r["strict"]):r for r in old["rows"]}
    def collect(pool,base,n,fold):
        all_jobs=[(base+i,i,s,strict) for i in range(n) for strict in (False,True) for s in range(4)]
        jobs=[q for q in all_jobs if (q[0],q[2],q[3]) not in done]
        for i,r in enumerate(pool.map(job,jobs,chunksize=1),1):
            done[r["seed"],r["seat"],r["strict"]]=r
            if i%24==0 or i==len(jobs):
                save(checkpoint,dict(meta=meta,rows=list(done.values())))
                print(fold,i,"of",len(jobs),flush=True)
        return [done[q[0],q[2],q[3]] for q in all_jobs]
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as p:
        dev=collect(p,a.seed,a.fit_boards,"fit")
        model=fit(dev)
        model.update(features=NAMES,proposal_goals=GOALS,threshold=.02)
        m=a.output.with_suffix(".model.json")
        save(m,model)
        held=collect(p,a.seed+2000,a.hold_boards,"hold")
    f,h=summarize(dev,model),summarize(held,model)
    enough=support(f,h)
    raw=a.output.with_suffix(".rollouts.json.gz")
    with raw.open("wb") as rf,gzip.GzipFile(fileobj=rf,mode="wb",mtime=0,filename="") as g:
        g.write(json.dumps(dict(fit=dev,hold=held),separators=(",",":")).encode())
    report=dict(meta=meta,fit=f,hold=h,has_goal_support=enough,pass_diagnostic=enough and passes(h),
                model_sha256=sha256(m.read_bytes()).hexdigest(),raw_sha256=sha256(raw.read_bytes()).hexdigest())
    save(a.output,report)
    checkpoint.unlink()
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
