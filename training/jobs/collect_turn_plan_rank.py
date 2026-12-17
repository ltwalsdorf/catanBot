"""Matched data on deterministic two-action plans that unlock an immediate point."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from collect_move_rank_replicated import init
from diagnose_dice_variance import dice
from fit_dense_value import CONTROL, PIN
from planning_action_value import context, features, FEATURES
from run import Simulation
import train_discard_horizon as core
from train_planning_v2 import save
import validate_strong as standard

SEED=31047000
TAPES=8
POINT=("settlement","city")
NAMES=tuple("first_"+n for n in FEATURES)+tuple("second_"+n for n in FEATURES)+("own_vp","max_rival_vp","total_cards")


def menu(g,b,v,family):
    """Only previews paid deterministic actions; alternatives newly unlock point sites."""
    before={a for a in v.actions if a.kind in POINT}
    actions=[(b.score(v,a),a) for a in v.actions if a.kind==family]
    actions.sort(key=lambda x:(-x[0],x[1].args))
    if not actions or actions[0][0]>=100:
        return ()
    pairs=[]
    for q,first in actions[:6]:
        shadow=deepcopy(g)
        shadow.step(first)
        if shadow.winner is not None or shadow.actor!=v.seat or shadow.turn!=v.turn:
            continue
        after=shadow.view()
        point=[(b.score(after,a),a) for a in after.actions if a.kind in POINT and a not in before]
        if not point:
            continue
        p,second=max(point,key=lambda x:(x[0],tuple(-v for v in x[1].args)))
        if p>=100:
            continue
        fx=features(b,v,first,q,context(v))
        fy=features(b,after,second,p,context(after))
        vector=(*fx,*fy,v.scores[v.seat]/10,max(s for i,s in enumerate(v.scores) if i!=v.seat)/10,sum(v.hand)/12)
        if len(vector)!=len(NAMES):
            raise ValueError("Wrong feature dimensions")
        pairs.append((p,q,first,second,vector))
    # Compare one nominated plan per position. Keep the named point,
    # then prefer the incumbent's most promising first move.
    if not pairs:
        return ()
    p,q,first,second,vector=max(pairs,key=lambda r:(r[0],r[1]))
    return first,second,vector


def set_trading_regime(sim,seat,strict):
    # Reuse the same underlying bots (and their observation state). Existing
    # bound observers still feed those same objects through the wrapper.
    for i,bot in enumerate(sim.bots):
        if i!=seat:
            base=bot.bot if isinstance(bot,core.Conservative) else bot
            sim.bots[i]=core.Conservative(base) if strict else base


def replay(sim,seat,actions,key,strict=None):
    memo={}
    for bot in sim.bots:
        model=getattr(getattr(bot,"bot",bot),"model",None)
        if model is not None:
            memo[id(model)]=model
    sim=deepcopy(sim,memo)
    if strict is not None:
        set_trading_regime(sim,seat,strict)
    g=sim.game
    g.dice=dice(key)
    start=g.turn
    pv=lambda: g.score(seat,True)-max(g.score(i,True) for i in range(4) if i!=seat)
    steps=[]
    for a in actions:
        if g.winner is not None:
            break
        assert g.actor==seat and g.turn==start
        g.validate(a)
        sim.advance(a)
        steps.append(a)
    near=None
    for _ in range(20000):
        if near is None and (g.turn>=start+8 or g.winner is not None):
            near=pv()
        if g.winner is not None:
            return dict(win=int(g.winner==seat),near=near,finish_turn=g.turn,
                        second=None if len(steps)<2 else (steps[1].kind,steps[1].args))
        b,v=sim.decision()
        a=b.choose(v)
        if len(steps)<2 and v.seat==seat and g.turn==start:
            steps.append(a)
        sim.advance(a)
    raise RuntimeError("Incomplete macro replay")


def collect(job):
    seed,offset,seat,strict=job
    order=offset%6
    start=(8,16,24,32)[(offset//6+seat)%4]
    family=("bank","road")[(offset//6+seat+order)%2]
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,seat,standard.ORDERS[order],strict),
                   resource_observers=True)
    record=dict(seed=seed,seat=seat,strict=strict,order=order,minimum=start,family=family,
                fold="held" if (offset//6)%4==3 else "development",candidates=0,position=None)
    for _ in range(20000):
        if sim.game.winner is not None:
            return record
        b,v=sim.decision()
        locked=bool(b.cert_queue) if v.seat==seat else False
        a=b.choose(v)
        if (record["position"] is None and v.seat==seat and v.turn>=start and v.phase=="main"
            and v.offer is None and max(v.scores)<9 and v.scores[seat]>=3 and not locked
            and not b.last_certificate and not b.last_winning_quote
            and a.kind in ("road","bank","city","settlement","buy","end")):
            record["candidates"]+=1
            plan=menu(sim.game,b,v,family)
            if plan:
                first,second,x=plan
                # The incumbent's actual first move is fixed. The first-only
                # arm changes only the first move, then defers to the incumbent.
                variants={"incumbent":(a,),"first_only":(first,),"macro":(first,second)}
                pos=dict(turn=v.turn,features=x,arms={})
                keys=[((seed*4+seat)*1024+v.turn)*16+t for t in range(TAPES)]
                played={}
                for name,seq in variants.items():
                    if seq not in played:
                        played[seq]=[replay(sim,seat,seq,key) for key in keys]
                    pos["arms"][name]=dict(plan=[(m.kind,m.args) for m in seq],labels=played[seq])
                record["position"]=pos
        sim.advance(a)
    raise RuntimeError("Incomplete source game")


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--boards",type=int,default=24)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if a.boards<24 or a.boards%24:
        p.error("Use complete 24-board blocks")
    d=Path("docs")
    ids={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    champ=(d/ids[CONTROL]["path"]).read_bytes()
    graph=(d/ids["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=PIN:
        raise ValueError("Unexpected incumbent")
    jobs=[(a.seed+1000*int(strict)+i,i,s,strict)
          for strict in (False,True) for i in range(a.boards) for s in range(4)]
    rows=[]
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(d/"runtime"),json.loads(champ),graph)) as ex:
        for row in ex.map(collect,jobs,chunksize=1):
            rows.append(row)
            if len(rows)%24==0:
                print(len(rows),"/",len(jobs),flush=True)
    z=a.output.with_suffix(".labels.json.gz")
    with z.open("wb") as raw,gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as out:
        out.write(json.dumps(rows,sort_keys=True,separators=(",",":")).encode())
    report=dict(seed=a.seed,tapes=TAPES,features=NAMES,source_games=len(rows),champion_sha256=PIN,
                graph_sha256=sha256(graph).hexdigest(),head=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),dataset_sha256=sha256(z.read_bytes()).hexdigest(),
                groups={})
    for r in rows:
        key="/".join((r["fold"],"strict" if r["strict"] else "ordinary",r["family"]))
        g=report["groups"].setdefault(key,dict(scheduled=0,realized=0,source_decisions=0,arms=Counter()))
        g["scheduled"]+=1
        g["source_decisions"]+=r["candidates"]
        if p:=r["position"]:
            g["realized"]+=1
            g["arms"].update({k:len(v["labels"]) for k,v in p["arms"].items()})
    save(a.output,report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
