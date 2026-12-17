"""Rank already-connected, equally priced settlement sites in midgame."""
from argparse import ArgumentParser
from collections import Counter
from board import TOUCHES,NEIGHBORS
from planning_economy_beam import access
from planning_v2 import production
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
from simulator import bank_rate
from planning_certified_finish import initial,steps,score
from train_project_menu_rank import pay
import train_discard_horizon as core
from train_expert_disagreement import candidates,fit,locked,outcomes,predict,vector,NAMES,TAPES,passes
from train_planning_v2 import save
import validate_strong as standard

GOALS=("port","deny","diversify")
PAID=("city","settlement","buy","road","bank")
SLOTS=("settlement",)


def eligible(v,a):
    return (v.phase=="main" and v.offer is None and a in v.actions and a.kind=="settlement"
            and 3<=v.scores[v.seat]<=7 and max(v.scores)<9)


def signature(v,after,site):
    """Only public production, bank prices and board reachability."""
    r=production(v.board,v.buildings,v.robber)[v.seat]
    extra=[0.]*5
    for t in TOUCHES[site]:
        n=v.board.numbers[t]
        if n and t!=v.robber:
            extra[v.board.resources[t]]+=(6-abs(n-7))/36
    port=sum(r[j]*(1/bank_rate(v.board.ports,after.buildings,v.seat,j)-
                   1/bank_rate(v.board.ports,v.buildings,v.seat,j)) for j in range(5))
    closed={site,*NEIGHBORS[site]}
    denial=sum(len(closed.intersection(access(v.buildings,v.roads,s))) for s in range(4) if s!=v.seat)
    diversity=sum(x/(1+8*y) for x,y in zip(extra,r,strict=True))
    return (port,float(denial),diversity),sum(extra)


def propose(bot,v,a,target,slot):
    if not eligible(v,a):
        return None
    others=[j for j in v.actions if j.kind==slot and j!=a]
    if not others or any(j.kind in PAID and bot.score(v,j)>=100 for j in v.actions):
        return None
    root=initial(v)
    old,income=signature(v,pay(v,root,a),a.args[0])
    i=GOALS.index(target)
    proposals=[]
    for j in others:
        after=pay(v,root,j)
        if score(after,v.seat)>=10:
            continue
        sig,prod=signature(v,after,j.args[0])
        gain=sig[i]-old[i]
        if gain>=(.013,1.,.035)[i] and prod>=income-.10:
            proposals.append((gain,prod,bot.score(v,j),j.args[0],j))
    if not proposals:
        return None
    gain,_,__,site,j=max(proposals,key=lambda z:z[:4])
    return j,gain,site


def branch(sim,memo,action,key,seat,build,other,site):
    s=deepcopy(sim,dict(memo))
    s.game.dice=dice(key^0x19CDDDA9C)
    sampled_future(s.game,key^0x346FF954F)
    cutoff=s.game.turn+8
    cards=0
    maritime=0
    discounts=0
    for _ in range(20000):
        g=s.game
        if g.winner is not None:
            return [int(g.winner==seat),g.turn],cards,maritime,discounts
        track=g.turn<cutoff
        start=len(g.events)
        if track and g.actor==seat and action.kind=="bank":
            maritime+=1
            discounts+=4-g.rate(seat,action.args[0])
        s.advance(action)
        if track:
            cards+=sum(sum(e.data[1]) for e in g.events[start:] if e.kind=="gain" and e.data[0]==seat)
        if g.winner is None:
            b,v=s.decision()
            action=b.choose(v)
    raise RuntimeError("Unfinished terminal continuation")


def job(args):
    seed,i,seat,strict,census=args
    order=i%6
    goal=GOALS[(i//6+seat)%3]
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
                and any(k.kind==slot and k!=a for k in v.actions)):
            r["eligible"]+=1
            b=propose(bot,v,a,goal,slot)
        if not b:
            sim.advance(a)
            continue
        act,uplift,site=b
        if census:
            r["position"]={"gain":uplift}
            return r
        memo={}
        for bot0 in sim.bots:
            model=getattr(getattr(bot0,"bot",bot0),"model",None)
            if model is not None: memo[id(model)]=model
        keys=[((seed*4+seat)*1024+v.turn)*16+t for t in range(TAPES)]
        both=[[branch(sim,memo,j,k,seat,a,act,site) for j in (a,act)] for k in keys]
        r["position"]=dict(turn=v.turn,actions=[[j.kind,j.args] for j in (a,act)],
            x=vector(bot,v,a,act),proposal_gain=uplift,target_site=site,tapes=keys,
            rollouts=[[q[0] for q in t] for t in both],
            early_cards=[[q[1] for q in t] for t in both],
            maritime_trades=[[q[2] for q in t] for t in both],discount_savings=[[q[3] for q in t] for t in both])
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
            for field in ("early_cards","maritime_trades","discount_savings"):
                h[field]=[sum(pair[j] for r in pos for pair in r["position"][field][lo:hi]) for j in range(2)]
        report[name]=o
    return report


def support(f,h):
    return (all(min(g["goal_support"].get(k,0) for k in GOALS)>=8 for g in f.values())
        and all(min(g["goal_support"].get(k,0) for k in GOALS)>=4 for g in h.values()))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seed",type=int,default=32947000)
    p.add_argument("--census",action="store_true")
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--fit-boards",type=int,default=36)
    p.add_argument("--hold-boards",type=int,default=36)
    a=p.parse_args()
    if any(n<=0 or n>=1000 or n%18 for n in (a.fit_boards,a.hold_boards)):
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
    if a.census:
        with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
            census=list(pool.map(job,[(a.seed+i,i,s,r,True) for i in range(a.fit_boards)
                                     for r in (False,True) for s in range(4)]))
        save(a.output,dict(meta=meta,rows=census))
        return
    checkpoint=a.output.with_suffix(".partial.json")
    done={}
    if checkpoint.exists():
        old=json.loads(checkpoint.read_text())
        if old["meta"]!=meta:raise ValueError("Incompatible checkpoint")
        done={(r["seed"],r["seat"],r["strict"]):r for r in old["rows"]}
    def collect(pool,base,n,fold):
        all_jobs=[(base+i,i,s,strict,False) for i in range(n) for strict in (False,True) for s in range(4)]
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
