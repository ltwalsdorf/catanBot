"""Rank paid moves that leave the exact funded construction available."""
from argparse import ArgumentParser
from collections import Counter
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
SLOTS=("buy","road","bank")


def eligible(v,a):
    return (v.phase=="main" and v.offer is None and a in v.actions and a.kind in GOALS
            and 3<=v.scores[v.seat]<=7 and max(v.scores)<9)


def preserves(v,root,build,first):
    after=pay(v,root,first)
    return (score(after,v.seat)<10 and covers(after.hand,COSTS[build.kind])
            and build in steps(after,v.seat,v.board,bank=False))


def propose(bot,v,a,target,slot):
    if not eligible(v,a) or a.kind!=target:
        return None
    if any(b.kind in PAID and bot.score(v,b)>=100 for b in v.actions):
        return None
    root=initial(v)
    choices=[b for b in v.actions if b.kind==slot and preserves(v,root,a,b)]
    # Scores only compare choices from the same preassigned family.
    if not choices:return None
    first=max(choices,key=lambda b:(bot.score(v,b),b.args))
    return first,bot.score(v,first)-bot.score(v,a)


def branch(sim,memo,action,key,seat,build,other):
    s=deepcopy(sim,dict(memo))
    s.game.dice=dice(key^0x19CDDDA9C)
    sampled_future(s.game,key^0x346FF954F)
    cutoff=s.game.turn+8
    built=0
    first_turn=s.game.turn
    at_site=False
    same=set()
    for _ in range(20000):
        g=s.game
        if g.winner is not None:
            return [int(g.winner==seat),g.turn],built,int(at_site),int(len(same)==2)
        if g.turn<cutoff and g.actor==seat and action.kind in GOALS:
            built+=1
        if g.actor==seat and g.turn<cutoff and action==build:
            at_site=True
        if g.actor==seat and g.turn==first_turn and action in (build,other):
            same.add(action)
        s.advance(action)
        if g.winner is None:
            b,v=s.decision()
            action=b.choose(v)
    raise RuntimeError("Unfinished terminal continuation")


def job(args):
    seed,i,seat,strict=args
    order=i%6
    goal=GOALS[(i//6+seat)%2]
    slot=SLOTS[(i//6+seat//2)%3]
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,seat,standard.ORDERS[order],strict),
                   resource_observers=True)
    r=dict(seed=seed,seat=seat,strict=strict,order=order,goal=goal,slot=slot,position=None,eligible=0,nonpreserving_seen=False)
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
            if not b and any(k.kind==slot and not preserves(v,initial(v),a,k) for k in v.actions):
                r["nonpreserving_seen"]=True
        if not b:
            sim.advance(a)
            continue
        act,uplift=b
        memo={}
        for bot0 in sim.bots:
            model=getattr(getattr(bot0,"bot",bot0),"model",None)
            if model is not None: memo[id(model)]=model
        keys=[((seed*4+seat)*1024+v.turn)*16+t for t in range(TAPES)]
        both=[[branch(sim,memo,j,k,seat,a,act) for j in (a,act)] for k in keys]
        r["position"]=dict(turn=v.turn,actions=[[j.kind,j.args] for j in (a,act)],
            x=vector(bot,v,a,act),score_difference=uplift,tapes=keys,
            rollouts=[[q[0] for q in t] for t in both],
            early_points=[[q[1] for q in t] for t in both],
            exact_site=[[q[2] for q in t] for t in both],same_turn_both=[[q[3] for q in t] for t in both])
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
                 scheduled_goals=dict(Counter(r["goal"] for r in g)),
                 nonpreserving_seen=sum(r["nonpreserving_seen"] for r in g))
        for h,(lo,hi) in zip(o["halves"],((0,3),(3,6))):
            for field in ("early_points","exact_site","same_turn_both"):
                h[field]=[sum(pair[j] for r in pos for pair in r["position"][field][lo:hi]) for j in range(2)]
        report[name]=o
    return report


def support(f,h):
    return (all(min(g["goal_support"].get(k,0) for k in GOALS)>=8 and len(g["slot_support"])>=2 for g in f.values())
        and all(min(g["goal_support"].get(k,0) for k in GOALS)>=4 and len(g["slot_support"])>=2 for g in h.values()))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seed",type=int,default=32647000)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--fit-boards",type=int,default=36)
    p.add_argument("--hold-boards",type=int,default=36)
    a=p.parse_args()
    if any(n<=0 or n>=1000 or n%36 for n in (a.fit_boards,a.hold_boards)):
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
