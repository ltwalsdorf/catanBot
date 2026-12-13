"""Local-search training for an Outcome Planning incumbent, using full self-play games."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,fields,replace
import json
from pathlib import Path
from random import Random
from statistics import mean

from planning_v2 import LearnedPlanningBot,parameters
from run import simulate
from train_planning_v2 import paired,scores,save


def evaluate_one(job):
    id, candidate_vector, incumbent_vector, seed, seats = job
    focal=parameters(candidate_vector)
    incumbent=parameters(incumbent_vector)
    wins=unfinished=points=0
    for s in seats:
        bots=[LearnedPlanningBot(seed*4+i,i,focal if s==i else incumbent) for i in range(4)]
        g,_=simulate(seed,bots=bots,resource_observers=True,limit=20_000)
        wins+=int(g.winner==s)
        unfinished+=int(g.winner is None)
        points+=g.score(s,True)
    return id,[seed,wins,len(seats),unfinished,points]


def tournament(pool, pool_of_policies, incumbent, seed, boards):
    source=asdict(incumbent)
    vector=[(id,asdict(p)) for id,p in pool_of_policies]
    jobs=((id,b,source,seed+i,(0,1,2,3)) for i in range(boards) for id,b in vector)
    out={key:[] for key,_ in pool_of_policies}
    for key,row in pool.map(evaluate_one,jobs,chunksize=3):out[key].append(row)
    return out


def variations(p,seed):
    yield "settlement diversity",replace(p,diversity=p.diversity*1.42,production=p.production*.85,city_resources=p.city_resources*.35)
    yield "opening growth",replace(p,production=p.production*1.32,diversity=p.diversity*.72,city_resources=p.city_resources*1.7)
    yield "stronger blocking",replace(p,robber=p.robber+0.75,trade_rival=p.trade_rival+.27)
    yield "less blocking",replace(p,robber=p.robber*.22)
    yield "save for cities",replace(p,buy_value=p.buy_value*.70,road_reserve=p.road_reserve+.30,city_resources=p.city_resources+.22)
    yield "development sprint",replace(p,buy_value=p.buy_value*1.32,army=p.army*1.28,road_value=p.road_value*.82)
    yield "road opportunist",replace(p,road_value=p.road_value*1.12,road_award=p.road_award*1.8,road_reserve=p.road_reserve+.15)
    yield "more trade",replace(p,trade=p.trade*1.36,trade_rival=p.trade_rival*.4)
    rng=Random(seed)
    for i in range(14):
        delta={f.name:round(min(4,max(0,getattr(p,f.name)+rng.gauss(0,max(.13,.30*getattr(p,f.name))))),5)
               for f in fields(p) if rng.random()<.38}
        yield f"variant-{i+1:02d}",replace(p,**delta)


def main():
    a=argparse.ArgumentParser()
    a.add_argument("--incumbent",type=Path,required=True)
    a.add_argument("--seed",type=int,default=2171000)
    a.add_argument("--workers",type=int,default=3)
    a.add_argument("--tune",type=int,default=16)
    a.add_argument("--screen",type=int,default=64)
    a.add_argument("--output",type=Path,required=True)
    p=a.parse_args()
    parent=parameters(json.loads(p.incumbent.read_text())["parameters"])
    pop=list(variations(parent,p.seed))
    report={"method":"Outcome policy local search with incumbent mirror opponents",
            "train_seed":p.seed,"screen_seed":p.seed+10000,"incumbent":str(p.incumbent.name),
            "train_boards":p.tune,"screen_boards":p.screen}
    with ProcessPoolExecutor(max_workers=p.workers) as pool:
        prelim=tournament(pool,pop+[("incumbent",parent)],parent,p.seed,p.tune)
        report["initial"]={k:scores(v) for k,v in prelim.items()}
        save(p.output,report)
        chosen=sorted(pop,key=lambda x:(report["initial"][x[0]]["rate"],report["initial"][x[0]]["mean_vp"]),reverse=True)[:5]
        screened=tournament(pool,chosen+[("incumbent",parent)],parent,p.seed+10000,p.screen)
        name,weights=max(chosen,key=lambda v:(scores(screened[v[0]])["rate"],scores(screened[v[0]])["mean_vp"]))
        report.update({"selected":name,"parameters":asdict(weights),"screen":{k:scores(v) for k,v in screened.items()},
                       "screen_paired":paired(screened[name],screened["incumbent"])})
        report["decision"]="strong validation eligible" if report["screen_paired"]["gain"]>=.02 and not any(scores(screened[k])["unfinished"] for k in (name,"incumbent")) else "reject: no worthwhile screen gain"
        save(p.output,report)
        print(name,report["screen_paired"], report["decision"],flush=True)

if __name__=="__main__":main()
