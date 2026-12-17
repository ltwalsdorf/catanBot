"""Fit a ranker on actual paid road/buy choices with two live award routes."""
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
from planning_v2 import production
from run import Simulation
from simulator import COSTS, DECK, available_road_sites, longest_road
import train_discard_horizon as core
import train_expert_disagreement as rank
from train_expert_disagreement import locked,outcomes,TAPES,passes
from train_planning_v2 import save
import validate_strong as standard

NAMES=("turn","score","leader","buy_direction","road_to_target","knights_to_target",
       "minimum_draws","road_growth","buy_production","road_production","deck_fraction",
       "rival_road","rival_army","road_pieces","incumbent_score_gap")
PAID=("road","buy","city","settlement","bank")


def fit(rows):
    # Reuse the paired-difference ridge fit; fit's no-data fallback uses its own schema.
    if not any(r["position"] for r in rows):
        return dict(center=[0.]*len(NAMES),scale=[1.]*len(NAMES),
                    weights=[0.]*(1+len(NAMES)),fit_positions=0)
    return rank.fit(rows)


def target(values, seat, minimum):
    rivals=max(values[i] for i in range(4) if i!=seat)
    return max(minimum,rivals+1)


def road_distance(buildings, roads, seat, site, goal):
    """Certify a concrete legal route costing this road plus at most one more."""
    after=list(roads)
    after[site]=seat
    direct=longest_road(buildings,after,seat)
    if direct>=goal:
        return 1
    # One edge can join several existing segments, so do not prune by current length.
    for another in available_road_sites(buildings,after,seat):
        after[another]=seat
        reaches=longest_road(buildings,after,seat)>=goal
        after[another]=None
        if reaches:
            return 2
    return None


def eligible(v,a):
    return (v.phase=="main" and v.offer is None and a in v.actions and a.kind in ("road","buy")
            and 3<=v.scores[v.seat]<=7 and max(v.scores)<9
            and v.road_award!=v.seat and v.army_award!=v.seat)


def menu(v):
    """Actual legal paid buys/roads; Army is possible, not known from hidden cards."""
    buy=next((a for a in v.actions if a.kind=="buy"),None)
    roads=[a for a in v.actions if a.kind=="road"]
    if buy is None or not roads:
        return None
    seat=v.seat
    army_target=target(v.knights_played,seat,3)
    own_knights=sum(k=="knight" for k,_ in v.development)
    needed=army_target-v.knights_played[seat]
    draws=needed-own_knights
    unknown=DECK.count("knight")-sum(v.knights_played)-own_knights
    if not 1<=draws<=min(2,v.development_remaining,unknown):
        return None
    lengths=[longest_road(v.buildings,v.roads,i) for i in range(4)]
    road_target=target(lengths,seat,5)
    # Even all the usable pieces cannot exceed this global upper bound.
    if road_target>min(15,v.roads.count(seat)+2):
        return None
    result={}
    for a in roads:
        if d:=road_distance(v.buildings,v.roads,seat,a.args[0],road_target):
            result[a]=d
    return buy,result,(needed,draws,lengths,road_target) if result else None


def propose(bot,v,a):
    m=menu(v)
    if m is None:
        return None
    buy,roads,meta=m
    if not roads or (a.kind=="road" and a not in roads):
        return None
    if any(j.kind in PAID and bot.score(v,j)>=100 for j in v.actions):
        return None
    road=a if a.kind=="road" else min(roads,key=lambda j:(roads[j],-bot.score(v,j),j.args[0]))
    b=buy if a.kind=="road" else road
    needed,draws,lengths,goal=meta
    seat=v.seat
    rates=production(v.board,v.buildings,v.robber)[seat]
    def funded(k):
        return min(rates[i]/c for i,c in enumerate(COSTS[k]) if c)
    x=[v.turn/100,v.scores[seat]/10,max(v.scores)/10,int(b.kind=="buy"),roads[road]/2,
       needed/4,draws/2,(goal-lengths[seat])/5,funded("buy"),funded("road"),
       v.development_remaining/25,max(lengths[j] for j in range(4) if j!=seat)/10,
       max(v.knights_played[j] for j in range(4) if j!=seat)/6,
       (15-v.roads.count(seat))/15,(bot.score(v,b)-bot.score(v,a))/10]
    return b,x,dict(roads=roads[road],knights=needed,draws=draws,road_target=goal)


def branch(sim,memo,action,key,seat):
    s=deepcopy(sim,dict(memo))
    s.game.dice=dice(key^0x52F311D9)
    sampled_future(s.game,key^0xC523111D)
    acquired=[None,None]
    for _ in range(20000):
        g=s.game
        for i,h in enumerate((g.road_award,g.army_award)):
            if h==seat and acquired[i] is None:
                acquired[i]=g.turn
        if g.winner is not None:
            return [int(g.winner==seat),g.turn],acquired
        s.advance(action)
        if g.winner is None:
            b,v=s.decision()
            action=b.choose(v)
    raise RuntimeError("Unfinished terminal continuation")


def job(args):
    seed,i,seat,strict=args
    order=i%6
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,seat,standard.ORDERS[order],strict),
                   resource_observers=True)
    r=dict(seed=seed,seat=seat,strict=strict,order=order,eligible=0,position=None,paid_menus=0)
    for _ in range(20000):
        if sim.game.winner is not None: return r
        bot,v=sim.decision()
        prior=locked(bot)
        a=bot.choose(v)
        hit=None
        if v.seat==seat and not prior and not locked(bot) and eligible(v,a):
            if {"road","buy"}.issubset({j.kind for j in v.actions}):
                r["eligible"]+=1
                hit=propose(bot,v,a)
        if v.seat==seat and v.phase=="main" and v.offer is None and v.road_award!=seat and v.army_award!=seat:
            r["paid_menus"]+=int({"road","buy"}.issubset({j.kind for j in v.actions}))
        if not hit:
            sim.advance(a)
            continue
        act,x,reach=hit
        memo={}
        for bot0 in sim.bots:
            model=getattr(getattr(bot0,"bot",bot0),"model",None)
            if model is not None: memo[id(model)]=model
        keys=[((seed*4+seat)*1024+v.turn)*16+t for t in range(TAPES)]
        both=[[branch(sim,memo,j,k,seat) for j in (a,act)] for k in keys]
        r["position"]=dict(turn=v.turn,actions=[[j.kind,j.args] for j in (a,act)],
            x=x,reach=reach,tapes=keys,
            rollouts=[[q[0] for q in t] for t in both],
            award_first=[[q[1] for q in t] for t in both])
        return r
    raise RuntimeError("Source game did not end")


def summarize(rows,model):
    report={}
    for name,strict in (("ordinary",False),("strict",True)):
        g=[r for r in rows if r["strict"]==strict]
        pos=[r["position"] for r in g if r["position"]]
        o=outcomes(g,model)
        o["paid_menus_before_capture"]=sum(r["paid_menus"] for r in g)
        for h,(lo,hi) in zip(o["halves"],((0,3),(3,6))):
            h["award_by_branch"]=[[sum(pair[j][k] is not None for p in pos for pair in p["award_first"][lo:hi])
                                  for k in range(2)] for j in range(2)]
        report[name]=o
    return report


def support(f,h):
    return all(min(g["support"].get(k,0) for k in ("road->buy","buy->road"))>=floor
               for panel,floor in ((f,8),(h,4)) for g in panel.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seed",type=int,default=33047000)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--fit-boards",type=int,default=36)
    p.add_argument("--hold-boards",type=int,default=36)
    a=p.parse_args()
    if any(n<=0 or n>=1000 or n%6 for n in (a.fit_boards,a.hold_boards)):
        p.error("Use complete order × seat rotations")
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
        model.update(features=NAMES,threshold=.02)
        m=a.output.with_suffix(".model.json")
        save(m,model)
        held=collect(p,a.seed+2000,a.hold_boards,"hold")
    f,h=summarize(dev,model),summarize(held,model)
    enough=support(f,h)
    raw=a.output.with_suffix(".rollouts.json.gz")
    with raw.open("wb") as rf,gzip.GzipFile(fileobj=rf,mode="wb",mtime=0,filename="") as g:
        g.write(json.dumps(dict(fit=dev,hold=held),separators=(",",":")).encode())
    report=dict(meta=meta,fit=f,hold=h,has_route_support=enough,pass_diagnostic=enough and passes(h),
                model_sha256=sha256(m.read_bytes()).hexdigest(),raw_sha256=sha256(raw.read_bytes()).hexdigest())
    save(a.output,report)
    checkpoint.unlink()
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
