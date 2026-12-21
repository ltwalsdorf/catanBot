"""Audit support for sequential economic decisions after one legal action swap."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
import json
from pathlib import Path
from subprocess import check_output

from collect_future_world_teacher import sampled_future
from diagnose_dice_variance import dice
from simulator import Action
from train_coverage_first_rank import write_raw
from train_first_menu_prevalence_rank import KEYS, core, locked, menu, pins as prior_pins, digest
from train_menu_relative_rank import tapes
from train_planning_v2 import save
from train_recent_pooled_economic_rank import memory

SEEDS={"fit":51247000,"hold":51249000}
BOARDS=84
FLOOR=16
DIRECTIONS=("road>end","bank>end","end>bank")


def jobs(fold):
    return [(SEEDS[fold]+i,i%6,p,s) for i in range(BOARDS)
            for p in range(4) for s in (False,True)]


def follow(sim,seat,first_turn,move,key):
    s=deepcopy(sim,memory(sim))
    g=s.game
    g.dice=dice(key^0x493C47)
    sampled_future(g,key^0x4931A9)
    g.validate(move)
    s.advance(move)
    own_turns=[]
    for offset in range(1,8001):
        if g.winner is not None:
            return {"status":"terminal","own_turns":own_turns}
        b,v=s.decision()
        if g.active==seat and v.turn>first_turn and v.turn not in own_turns:
            if len(own_turns)==2:
                return {"status":"window","own_turns":own_turns}
            own_turns.append(v.turn)
        guard=locked(b)
        a=b.choose(v)
        if g.active==seat and v.seat==seat and own_turns and not guard and not locked(b):
            q=menu(b,v,a,offset)
            if q is not None:
                return {"status":"menu","own_turns":own_turns,"position":q}
        s.advance(a)
    raise RuntimeError("Branch did not exit its horizon")


def source_trace(keys):
    s=core.source(*keys)
    r=dict(zip(KEYS,keys,strict=True))
    for step in range(20000):
        if s.game.winner is not None:
            return {**r,"position":None}
        b,v=s.decision()
        guard=locked(b)
        a=b.choose(v)
        if v.seat==r["seat"] and not guard and not locked(b):
            p=menu(b,v,a,step)
            if p and p["direction"] in DIRECTIONS:
                k,args=p["actions"][1]
                alt=Action(k,tuple(args))
                assert alt!=a and alt in v.actions
                key=tapes({**r,"position":p},1)[0]
                return {**r,"position":p,"tape":key,"next":[follow(s,v.seat,v.turn,move,key)
                                                               for move in (a,alt)]}
        s.advance(a)
    raise RuntimeError("Source did not finish")


def report(rows):
    out={}
    for strict in (False,True):
        population=[r for r in rows if r["strict"]==strict]
        found=[r for r in population if r["position"]]
        paired=Counter()
        arms=[Counter(),Counter()]
        strata={}
        for r in found:
            x=r["position"]["direction"]
            a,b=r["next"]
            pair=a["status"]+"|"+b["status"]
            paired[pair]+=1
            for arm,branch in zip(arms,(a,b),strict=True):
                if branch["status"]=="menu":
                    arm[branch["position"]["direction"]]+=1
            if pair=="menu|menu":
                for q,n in enumerate((a,b)):
                    k=f'{q}:{x}/{n["position"]["direction"]}'
                    strata.setdefault(k,set()).add(r["seed"])
        support={k:len(v) for k,v in sorted(strata.items())}
        common=sorted(k[2:] for k,v in support.items()
                      if k.startswith("0:") and min(v,support.get("1:"+k[2:],0))>=FLOOR)
        out[str(int(strict))]=dict(source_games=len(population),first_prefixes=len(found),
            first=dict(Counter(r["position"]["direction"] for r in found)),
            joint_status=dict(paired),next_directions=[dict(x) for x in arms],
            transition_distinct_boards=support,common_supported=common)
    return out


def pinner():
    ini,h=prior_pins()
    return ini,{**h,"sequential_probe":digest(Path(__file__))}


def run(p,workers):
    ini,pins=pinner()
    result=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins=pins,seeds=SEEDS,boards=BOARDS,floor=FLOOR,
                horizon_focal_turns=2,stage="conditional action-support census",folds={})
    with ProcessPoolExecutor(workers,initializer=core.core.init,initargs=ini) as pool:
        for fold in SEEDS:
            rows=list(pool.map(source_trace,jobs(fold),chunksize=2))
            f=p.with_suffix(f".{fold}.json.gz")
            result["folds"][fold]=dict(sha256=write_raw(f,rows),summary=report(rows))
            save(p,result)
            print(fold,result["folds"][fold]["summary"],flush=True)


def audit(p):
    r=json.loads(p.read_bytes())
    ini,h=pinner()
    assert r["pins"]==h and r["seeds"]==SEEDS and r["boards"]==BOARDS
    core.core.init(*ini)
    seen=set()
    checks=0
    for fold in SEEDS:
        f=p.with_suffix(f".{fold}.json.gz")
        assert digest(f)==r["folds"][fold]["sha256"]
        rows=json.loads(gzip.decompress(f.read_bytes()))
        keys=[tuple(x[k] for k in KEYS) for x in rows]
        assert keys==jobs(fold)
        uses={x["tape"] for x in rows if x["position"]}
        assert len(uses)==sum(bool(x["position"]) for x in rows) and not seen&uses
        seen|=uses
        assert report(rows)==r["folds"][fold]["summary"]
        audited=set()
        for x,k in zip(rows,keys,strict=True):
            p1=x["position"]
            if p1:
                assert x["tape"]==tapes(x,1)[0] and p1["direction"] in DIRECTIONS
                for n in x["next"]:
                    assert n["own_turns"]==sorted(set(n["own_turns"])) and len(n["own_turns"])<=2
                    assert all(t>p1["turn"] for t in n["own_turns"])
                    if n["status"]=="menu":
                        assert n["position"]["turn"] in n["own_turns"]
            cell=(x["strict"],None if not p1 else p1["direction"])
            if cell not in audited:
                assert source_trace(k)==x
                audited.add(cell)
                checks+=1
    d=dict(passed=True,exact_replays=checks,matched_prefixes=len(seen),report_sha256=digest(p))
    save(p.with_suffix(".audit.json"),d)
    print(d)


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    ap.add_argument("--audit",action="store_true")
    a=ap.parse_args()
    if a.audit:
        audit(a.output)
    else:
        run(a.output,a.workers)
