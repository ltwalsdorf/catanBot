"""Learn from goal-directed legal move proposals, using matched terminal outcomes."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from board import TILES
from fit_dense_value import CONTROL,PIN
from planning_certified_finish import advance,initial,score
from planning_economy_beam import access
from planning_v2 import production
from run import Simulation
from simulator import COSTS,bank_rate
from train_expert_disagreement import branch,candidates,fit,locked,outcomes,passes,vector,NAMES,TAPES
from collect_search_teacher import init
import train_discard_horizon as core
from train_planning_v2 import save
import validate_strong as standard

GOALS=("city","settlement","buy")
PAID=(*GOALS,"road","bank")
DICE_WEIGHTS={n:6-abs(n-7) for n in range(2,13)}


def buy(v,state):
    bank=tuple(n+c for n,c in zip(state.bank,COSTS["buy"],strict=True))
    hand=tuple(n-c for n,c in zip(state.hand,COSTS["buy"],strict=True))
    return replace(state,bank=bank,hand=hand)


def pay(v,state,a):
    return buy(v,state) if a.kind=="buy" else advance(state,v.seat,v.board,a)


def min_deficit(hand,cost):
    return sum(max(0,c-h) for h,c in zip(hand,cost,strict=True))


def rates(v,state):
    """Per-roll possible payments under frozen public production and bank supply."""
    ledger={n:[[0]*5 for _ in range(4)] for n in DICE_WEIGHTS}
    for t,n in enumerate(v.board.numbers):
        if not n or t==v.robber:
            continue
        r=v.board.resources[t]
        for corner in TILES[t]:
            b=state.buildings[corner]
            if b is not None:
                seat,count=b
                ledger[n][seat][r]+=count
    for n,p in ledger.items():
        left=list(state.bank)
        for r in range(5):
            if sum(k[r] for k in p)>state.bank[r]:
                claimants=sum(k[r]>0 for k in p)
                for k in p:
                    k[r]=min(state.bank[r],k[r]) if claimants==1 else 0
            left[r]-=sum(k[r] for k in p)
        yield DICE_WEIGHTS[n],p[v.seat],left


def merit(v,state,a,goal):
    """Project proxy only: no unrevealed card or future trade is assumed.

    One frozen public payout feeds a goal-specific build. If not funded, one
    payable maritime conversion is considered; policy continuation is not bound.
    """
    p=v.seat
    if goal=="city":
        legal=state.buildings.count((p,2))<4 and (p,1) in state.buildings
    elif goal=="settlement":
        legal=bool(access(state.buildings,state.roads,p))
    else:
        legal=v.development_remaining>(a.kind=="buy")
    d=COSTS[goal]
    h=state.hand
    q=tuple(bank_rate(v.board.ports,state.buildings,p,r) for r in range(5))
    value=0.
    if legal:
        for w,gain,left in rates(v,state):
            hh=tuple(x+y for x,y in zip(h,gain,strict=True))
            need=min_deficit(hh,d)
            if need==0:
                v0=1.
            elif need==1 and left[(take:=next(i for i in range(5) if d[i]>hh[i]))]>0 and any(
                 i!=take and hh[i]-d[i]>=q[i] for i in range(5)):
                v0=.72
            else:
                v0=.42/(1+need)
            value+=w*v0/36
    own_income=sum(production(v.board,state.buildings,v.robber)[p])
    # Goal completion earns immediate credit; residual access and economy
    # break ties rather than smuggling in the incumbent's action preference.
    return (1.05*(a.kind==goal)+.72*value+.22*own_income+
            .08*min(3,len(access(state.buildings,state.roads,p)))+.012*min(7,sum(h)))


def propose(bot,v,a,goal):
    if (v.phase!="main" or v.offer is not None or a.kind not in PAID or
        not 3<=v.scores[v.seat]<=7 or max(v.scores)>=9 or bot.score(v,a)>=100):
        return None
    root=initial(v)
    ranked=[]
    anchor_score=bot.score(v,a)
    for j in v.actions:
        if j.kind not in PAID:
            continue
        s=bot.score(v,j)
        if s>=100:
            return None
        # Unbounded heuristic outliers are not credible project proposals.
        if s>=anchor_score-4.0 or j==a:
            ranked.append((j.kind,j.args,j,pay(v,root,j)))
    if any(score(node,v.seat)>=10 for _,__,j,node in ranked):
        return None
    root_value=merit(v,pay(v,root,a),a,goal)
    options=[(merit(v,node,j,goal)-root_value,k,args,j) for k,args,j,node in ranked if j.kind!=a.kind]
    if not options:
        return None
    uplift,_,__,j=max(options,key=lambda z:z[:3])
    return (j,uplift) if uplift>=.10 and candidates(v,a,j) else None


def job(args):
    seed,i,seat,strict=args
    order=i%6
    goal=GOALS[(i//6+seat)%3]
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,seat,standard.ORDERS[order],strict),
                   resource_observers=True)
    r=dict(seed=seed,seat=seat,strict=strict,order=order,goal=goal,position=None,eligible=0)
    for _ in range(20000):
        if sim.game.winner is not None: return r
        bot,v=sim.decision()
        prior=bool(getattr(bot,"cert_queue",()))
        a=bot.choose(v)
        b=None
        if (v.seat==seat and v.turn>=10 and not prior and not locked(bot) and v.phase=="main"
            and a.kind in PAID and v.offer is None and sum(k.kind in PAID and k.kind!=a.kind for k in v.actions)):
            r["eligible"]+=1
            b=propose(bot,v,a,goal)
        if not b:
            sim.advance(a)
            continue
        act,uplift=b
        memo={}
        for bot0 in sim.bots:
            model=getattr(getattr(bot0,"bot",bot0),"model",None)
            if model is not None: memo[id(model)]=model
        keys=[((seed*4+seat)*1024+v.turn)*16+t for t in range(TAPES)]
        r["position"]=dict(turn=v.turn,actions=[[j.kind,j.args] for j in (a,act)],
            x=vector(bot,v,a,act),project_uplift=uplift,tapes=keys,
            rollouts=[[branch(sim,memo,j,k,seat) for j in (a,act)] for k in keys])
        return r
    raise RuntimeError("Source game did not end")


def summarize(rows,model):
    return {k:{**outcomes(g,model),"goal_support":dict(Counter(r["goal"] for r in g if r["position"])),
               "selected_goal_support":dict(Counter(r["goal"] for r in g))}
            for k,s in (("ordinary",False),("strict",True))
            if (g:=[r for r in rows if r["strict"]==s])}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seed",type=int,default=32347000)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--fit-boards",type=int,default=36)
    p.add_argument("--hold-boards",type=int,default=18)
    a=p.parse_args()
    if any(n<=0 or n>=1000 or n%18 for n in (a.fit_boards,a.hold_boards)):
        p.error("Use complete order × seat × project rotations")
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
    enough=(all(min(g["goal_support"].get(k,0) for k in GOALS)>=5 for g in f.values()) and
            all(min(g["goal_support"].get(k,0) for k in GOALS)>=2 and g["positions"]>=12 for g in h.values()))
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
