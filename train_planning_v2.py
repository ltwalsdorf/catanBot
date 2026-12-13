"""Successive-halving game-outcome optimization and fixed-board promotion."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields, replace
import json
from math import sqrt
from pathlib import Path
from random import Random
from statistics import mean, stdev
from time import perf_counter

from planning_v2 import LearnedPlanningBot, PlanningParameters, parameters
from run import Bot, simulate
from tournament import OPPONENTS
from weighted_bot import PLANNING_WEIGHTS, TUNED_WEIGHTS, WeightedBot, Weights

# Training opponents differ from the locked promotion tournament.
TRAIN = (
    (None, (PLANNING_WEIGHTS, True), (TUNED_WEIGHTS, True)),
    ((Weights(production=1.65,diversity=1.6,expansion=0.65,development=2.2,plan_builds=True),False),
     (Weights(city_resources=1.3,city_focus=1.1,production=1.55,development=0.7,expansion=1.0),False),
     (Weights(expansion=1.4,development=1.6,road_race=1.0,plan_builds=True),True)),
)
MIXED = tuple(None if x is None else (x,False) for x in OPPONENTS)
DIRECT = ((PLANNING_WEIGHTS,True),)*3

def play_batch(job):
    name, data, lineup, seed, seats = job
    vector=None if data is None else parameters(data)
    wins,unresolved,points=[],0,0
    for seat in seats:
        bot_seed=seed*4+seat
        candidate=WeightedBot(bot_seed,seat,PLANNING_WEIGHTS) if vector is None else LearnedPlanningBot(bot_seed,seat,vector)
        opponents=iter(lineup)
        bots=[]
        for i in range(4):
            if i==seat:
                bots.append(candidate)
            else:
                other=next(opponents)
                bots.append(Bot(seed*4+i) if other is None else WeightedBot(seed*4+i,i,other[0],use_tracker=other[1]))
        game,_=simulate(seed,bots=bots,limit=2500,resource_observers=True)
        wins.append(int(game.winner==seat))
        unresolved+=int(game.winner is None)
        points+=game.score(seat,True)
    return name,seed,sum(wins),unresolved,points,len(seats)

def run(pool, candidates, seed, boards, kind):
    variants=[(name,asdict(p) if p is not None else None) for name,p in candidates]
    jobs=[]
    for offset in range(boards):
        lineup=TRAIN[offset%len(TRAIN)] if kind=="train" else MIXED if kind=="mixed" else DIRECT
        for name,p in variants:
            jobs.append((name,p,lineup,seed+offset,(0,1,2,3)))
    out={name:[] for name,_ in variants}
    for name,seed,wins,unfinished,vp,n in pool.map(play_batch,jobs,chunksize=3):
        out[name].append([seed,wins,n,unfinished,vp])
    return out

def scores(rows):
    wins=sum(x[1] for x in rows)
    games=sum(x[2] for x in rows)
    rates=[x[1]/x[2] for x in rows]
    low,high=ci(rates)
    return {"wins":wins,"games":games,"rate":wins/games,"ci95":[max(0,low),min(1,high)],
            "unfinished":sum(x[3] for x in rows),"mean_vp":sum(x[4] for x in rows)/games}

def ci(values):
    avg=mean(values)
    m=1.96*stdev(values)/sqrt(len(values)) if len(values)>1 else 1
    return avg-m,avg+m

def paired(candidates, control):
    assert [x[0] for x in candidates]==[x[0] for x in control]
    d=[x[1]/x[2]-y[1]/y[2] for x,y in zip(candidates,control)]
    return {"gain":mean(d),"ci95":ci(d)}

def draws(seed, n, parent):
    rng=Random(seed)
    yield "untrained",parent
    yield "road restraint",replace(parent,road_value=0.62,road_reserve=1.15,buy_value=1.5,army=0.9)
    yield "city economy",replace(parent,production=1.5,diversity=1.45,city_resources=0.55,road_reserve=1.2,buy_value=0.45)
    yield "development tempo",replace(parent,buy_value=2.0,army=1.05,city_resources=0.35,road_value=0.95)
    yield "expansion tempo",replace(parent,road_value=1.55,road_award=0.85,buy_value=0.4,road_reserve=0.3)
    for i in range(n):
        change={}
        for f in fields(parent):
            value=getattr(parent,f.name)
            if rng.random()<0.65:
                new=value+rng.gauss(0,max(0.32,0.50*value))
                change[f.name]=round(min(4,max(0,new)),5)
        yield f"trial-{i+1:02d}",replace(parent,**change)

def save(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    part=path.with_suffix(".tmp")
    part.write_text(json.dumps(data,indent=2)+"\n")
    part.replace(path)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,default=2071000)
    ap.add_argument("--workers",type=int,default=6)
    ap.add_argument("--trials",type=int,default=12)
    ap.add_argument("--tune-boards",type=int,default=18)
    ap.add_argument("--screen-boards",type=int,default=80)
    ap.add_argument("--holdout-boards",type=int,default=756)
    ap.add_argument("--direct-boards",type=int,default=256)
    ap.add_argument("--parent",type=Path)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    started=perf_counter()
    parent=PlanningParameters() if args.parent is None else parameters(json.loads(args.parent.read_text())["parameters"])
    candidates=list(draws(args.seed,args.trials,parent))
    report={"method":"Game-outcome parameter search (two disjoint selection panels)",
            "seed":args.seed,"opponents":{"training":"alternating diverse heuristic panels","promotion":"locked repository mixed tournament","direct":"three frozen planning bots"}}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        round1=run(pool,candidates,args.seed,args.tune_boards,"train")
        ranked=sorted(candidates,key=lambda pair:(scores(round1[pair[0]])["rate"],scores(round1[pair[0]])["mean_vp"]),reverse=True)
        report["initial"]={name:scores(round1[name]) for name,_ in ranked}
        save(args.output,report)
        print("Initial:",[(n,report["initial"][n]["wins"]) for n,_ in ranked[:8]],flush=True)
        screen=run(pool,ranked[:5]+[("frozen",None)],args.seed+10000,args.screen_boards,"train")
        selected,policy=max(ranked[:5],key=lambda pair:(scores(screen[pair[0]])["rate"],scores(screen[pair[0]])["mean_vp"]))
        report.update({"selected":selected,"parameters":asdict(policy),"screen":{n:scores(x) for n,x in screen.items()},
                       "screen_paired":paired(screen[selected],screen["frozen"])})
        save(args.output,report)
        print("Screen:",selected,report["screen_paired"],flush=True)
        if report["screen_paired"]["gain"] < 0.005:
            report["decision"]="reject: no improvement on the selection screen"
        else:
            confirm=run(pool,[("candidate",policy),("frozen",None)],args.seed+20000,args.holdout_boards,"mixed")
            report["mixed"]={"panel_start":args.seed+20000,"boards":args.holdout_boards,"summary":{n:scores(x) for n,x in confirm.items()},"paired":paired(confirm["candidate"],confirm["frozen"]),"results":confirm}
            save(args.output,report)
            print("Mixed held-out:",report["mixed"]["paired"],flush=True)
            primary=report["mixed"]
            if primary["paired"]["ci95"][0]<=0 or primary["paired"]["gain"]<0.02 or any(x["unfinished"] for x in primary["summary"].values()):
                report["decision"]="reject: mixed-opponent promotion gate was not met"
            else:
                direct=run(pool,[("candidate",policy),("frozen",None)],args.seed+30000,args.direct_boards,"direct")
                report["direct"]={"panel_start":args.seed+30000,"boards":args.direct_boards,"summary":{n:scores(x) for n,x in direct.items()},"paired":paired(direct["candidate"],direct["frozen"]),"results":direct}
                guard=report["direct"]
                report["decision"]="promote" if guard["paired"]["ci95"][0]>-0.03 and not any(x["unfinished"] for x in guard["summary"].values()) else "reject: frozen-planning robustness gate was not met"
                print("Direct held-out:",guard["paired"],flush=True)
    report["wall_seconds"]=round(perf_counter()-started,1)
    save(args.output,report)
    print(report["decision"],flush=True)

if __name__=="__main__":
    main()
