"""First paid road: isolate directly buildable settlement access and its realization."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

from board import NEIGHBORS, TOUCHES
from simulator import Action, COSTS, longest_road
from planning_economy_beam import access
from train_expert_disagreement import locked
from train_recent_pooled_economic_rank import memory, dice, sampled_future
from train_planning_v2 import save
import train_coverage_first_rank as core
import train_graph_proposal_strata as framework

SEED=48347000
BOARDS=84
KEYS=("seed","order","seat","strict")
TAPES=8


def menu(bot,v,a,step):
    seat=v.seat
    legal=[b for b in v.actions if b.kind=="road"]
    if max(v.scores)>=8 or v.scores[seat]>5 or len(legal)<2 or any(bot.score(v,b)>=100 for b in legal):
        return None
    hand=[h-c for h,c in zip(v.hand,COSTS["road"],strict=True)]
    deficit=sum(max(0,c-h) for h,c in zip(hand,COSTS["settlement"],strict=True))
    if deficit>2:
        return None
    initial=set(access(v.buildings,v.roads,seat))
    rival={site for p in range(4) if p!=seat for site in access(v.buildings,v.roads,p)}
    def safe(site):
        return not ({site,*NEIGHBORS[site]}&rival)
    def value(site):
        return sum(6-abs(7-v.board.numbers[t]) for t in TOUCHES[site]
                   if v.board.numbers[t] and t!=v.robber)
    records={}
    for b in legal:
        roads=list(v.roads)
        roads[b.args[0]]=seat
        if longest_road(v.buildings,roads,seat)>=5:
            continue
        targets=sorted(set(access(v.buildings,tuple(roads),seat))-initial)
        viable=[s for s in targets if safe(s) and value(s)>=4]
        records[b]=(targets,viable,max(map(value,viable),default=0))
    if a not in records:
        return None
    best=max(records,key=lambda b:(len(records[b][1]),records[b][2],bot.score(v,b),-b.args[0]))
    if len(records[best][1])<=len(records[a][1]):
        return None
    return dict(step=step,turn=v.turn,deficit=deficit,actions=[list(a.args),list(best.args)],
                targets=[records[b][0] for b in (a,best)],safe=[records[b][1] for b in (a,best)])


def jobs():
    return [(SEED+i,i%6,p,s) for i in range(BOARDS) for p in range(4) for s in (False,True)]


def trace(keys,expected=None):
    sim=core.source(*keys)
    for i in range(20000):
        if sim.game.winner is not None:
            return None,None
        bot,v=sim.decision()
        prior=locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and v.phase=="main" and a.kind=="road":
            return (None if prior or locked(bot) else menu(bot,v,a,i)),sim
        sim.advance(a)
    raise RuntimeError("Unfinished source")


def census(keys):
    p,_=trace(keys)
    return {**dict(zip(KEYS,keys,strict=True)),"position":p}


def selection(rows):
    out=[]
    for style in (False,True):
        seen=set()
        for r in rows:
            if r["strict"]!=style or not r["position"] or r["seed"] in seen:
                continue
            out.append(r)
            seen.add(r["seed"])
            if len(seen)==12:
                break
    return out


def branch(sim,entity,targets,tape,seat):
    s=deepcopy(sim,memory(sim))
    g=s.game
    g.dice=dice(tape^0x326D59)
    sampled_future(g,tape^0x326D3A)
    start=g.turn
    have=made=False
    first_next=None
    s.advance(Action("road",tuple(entity)))
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),g.turn,int(have),int(made),first_next]
        b,v=s.decision()
        a=b.choose(v)
        if v.seat==seat and g.active==seat and g.turn>start and first_next is None:
            first_next=g.turn
        if v.seat==seat and g.active==seat and (g.turn==start or g.turn==first_next):
            have|=any(x.kind=="settlement" and x.args[0] in targets for x in v.actions)
            made|=a.kind=="settlement" and a.args[0] in targets
        s.advance(a)
    raise ValueError("Unfinished tape")


def label(r):
    p,sim=trace(tuple(r[k] for k in KEYS))
    if p!=r["position"]:
        raise ValueError("First paid road did not replay")
    tapes=[r["seed"]*4096+r["seat"]*128+int(r["strict"])*64+i for i in range(TAPES)]
    return dict(row=r,tapes=tapes,outcomes=[
        [branch(sim,a,t,k,r["seat"]) for a,t in zip(p["actions"],p["targets"],strict=True)] for k in tapes])


def metrics(rows,census_rows):
    out={}
    for strict in (False,True):
        c=Counter()
        c["coverage"]=sum(r["strict"]==strict and r["position"] is not None for r in census_rows)
        for r in rows:
            if r["row"]["strict"]!=strict:
                continue
            c["menus"]+=1
            for pair in r["outcomes"]:
                c["tapes"]+=1
                for tag,v in zip(("natural","direct_safe"),pair,strict=True):
                    for key,idx in (("wins",0),("legal_target",2),("built_target",3)):
                        c[tag+"_"+key]+=v[idx]
                    c[tag+"_no_next_turn"]+=v[4] is None
        out[str(int(strict))]=dict(c)
    return out


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    o=a.output
    init,pins=framework.setup()
    with ProcessPoolExecutor(7,initializer=core.core.init,initargs=init) as pool:
        data=list(pool.map(census,jobs(),chunksize=2))
        sel=selection(data)
        rows=list(pool.map(label,sel))
    report=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=SEED,pins=pins,
                job=sha256(Path(__file__).read_bytes()).hexdigest(),diagnostic=metrics(rows,data),
                files={n:core.write_raw(o.with_suffix(f".{n}.json.gz"),d)
                       for n,d in (("census",data),("labels",rows))})
    save(o,report)
    print(report["diagnostic"],flush=True)


if __name__=="__main__":
    main()
