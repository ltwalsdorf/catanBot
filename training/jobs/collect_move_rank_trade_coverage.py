"""Development-only paired legal domestic quote and premium-counter menus."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
from hashlib import sha256
from itertools import combinations_with_replacement
import json
from pathlib import Path
from subprocess import check_output

from collect_move_rank_replicated import init
from diagnose_dice_variance import dice
from fit_dense_value import CONTROL, PIN
from planning_premium_reply import projects, value
from resource_tracker import change
from run import Simulation
from simulator import Action, covers
import train_discard_horizon as core
from train_planning_v2 import save
import validate_strong as standard

TAPES = 8
SEED = 30647000
COUNTER = Action("counter")
ECON = ("city","settlement","road","buy","bank","end")


def options(bot, v, anchor, kind):
    """Candidates see own resources, public state and public offer terms only."""
    if kind == "outgoing":
        moves = [a for a in v.actions if a.kind in ECON]
        scored = [(bot.score(v, a), a) for a in moves]
        if not scored or max(score for score,_ in scored) >= 100:
            return ()
        return (max(scored, key=lambda z:z[0])[1],)
    o = v.offer
    if COUNTER not in v.actions or o is None or not covers(v.hand, o.take):
        return ()
    if sum(o.give) != 1 or sum(o.take) != 1 or anchor.kind not in ("accept","counter","reject"):
        return ()
    starts = o.give
    excludes = o.take.index(1)
    goals = projects(v, v.seat)
    results = []
    for n in (2, 3):
        if n > v.hand_sizes[o.maker]:
            continue
        candidates = []
        for extras in combinations_with_replacement([i for i in range(5) if i != excludes], n-1):
            payment = tuple(c + extras.count(i) for i,c in enumerate(starts))
            a = Action("counter",(o.maker,o.take,payment))
            if a != anchor:
                h = change(v.hand,o.take,payment)
                candidates.append((value(h,goals),a))
        if candidates:
            results.append(max(candidates,key=lambda z:z[0])[1])
    return tuple(results)


def public_row(v, action):
    o=v.offer
    return dict(turn=v.turn,seat=v.seat,scores=v.scores,hand=v.hand,
                hand_sizes=v.hand_sizes,offer=None if o is None else [o.maker,o.target,o.give,o.take],
                action=[action.kind,action.args])


def branch(sim, move, key, seat):
    memo = {}
    for bot in sim.bots:
        model = getattr(getattr(bot,"bot",bot),"model",None)
        if model is not None:
            memo[id(model)] = model
    sim = deepcopy(sim, memo)
    g = sim.game
    g.dice = dice(key)
    offset = len(g.events)
    start = g.turn
    g.validate(move)
    sim.advance(move)
    build_stop = len(g.events)-offset
    # End at the close of precisely this negotiation (not a later quote).
    for _ in range(24):
        if g.offer is None or g.winner is not None:
            break
        b,v = sim.decision()
        sim.advance(b.choose(v))
    else:
        raise RuntimeError("Negotiation did not close")
    build_stop = len(g.events)-offset
    own_terms = move.args if move.kind in ("offer","counter") else None
    acceptance = confirmed = exact = 0
    net = 0
    for e in g.events[offset:]:
        if e.kind=="accept":
            acceptance += 1
        if e.kind=="trade":
            o=e.data[0]
            if seat in (o.maker,o.target):
                confirmed += 1
                net += (sum(o.take)-sum(o.give)) * (1 if o.maker==seat else -1)
                if own_terms and o.maker==seat and (o.give,o.take)==own_terms[1:]:
                    exact += 1
    for _ in range(20000):
        if g.winner is not None:
            events = g.events[offset:]
            own_builds = sum(e.kind=="build" and e.data[0]==seat and e.data[1] in ("road","city","settlement")
                             for e in events[:build_stop])
            return [int(g.winner==seat),acceptance,confirmed,exact,net,own_builds,g.turn]
        if g.turn < start+4:
            build_stop = len(g.events)-offset
        b,v=sim.decision()
        sim.advance(b.choose(v))
        if g.turn < start+4:
            build_stop = len(g.events)-offset
    raise RuntimeError("Incomplete branch")


def job(data):
    seed,i,seat,strict=data
    order=i%6
    minimum=(8,16,24,32)[(i//6+seat)%4]
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,seat,standard.ORDERS[order],strict),
                   resource_observers=True)
    counts=Counter()
    picks={}
    for _ in range(20000):
        if sim.game.winner is not None:
            return dict(seed=seed,order=order,seat=seat,strict=strict,minimum=minimum,counts=counts,menus=picks)
        b,v=sim.decision()
        locked=bool(b.cert_queue) if v.seat==seat else False
        a=b.choose(v)
        if v.seat==seat and v.phase=="main":
            o=v.offer
            kind=("outgoing" if a.kind=="offer" and o is None else
                  "incoming" if o is not None and o.target==seat and
                  a.kind in ("accept","counter","reject") else None)
            if kind:
                counts[kind+"_"+a.kind]+=1
                if kind=="incoming" and sum(o.give)==sum(o.take)==1 and covers(v.hand,o.take):
                    counts["payable_even_"+a.kind]+=1
                if (kind not in picks and v.turn>=minimum and max(v.scores)<9 and not locked
                    and not b.last_certificate and not b.last_winning_quote):
                    alt=options(b,v,a,kind)
                    if alt:
                        base=((seed*4+seat)*1024+v.turn)*32+(16 if kind=="incoming" else 0)
                        picks[kind]=[dict(public_row(v,x),labels=[branch(sim,x,base+t,seat)
                                                  for t in range(TAPES)]) for x in (a,*alt)]
        sim.advance(a)
    raise RuntimeError("Incomplete source game")


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--boards",type=int,default=24)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if a.boards%24 or a.boards<24:
        p.error("Use a whole number of 24-board blocks")
    d=Path("docs")
    i={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    champ=(d/i[CONTROL]["path"]).read_bytes()
    graph=(d/i["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=PIN:
        raise ValueError("Incumbent mismatch")
    work=[(SEED+1000*int(strict)+i,i,s,strict) for strict in (False,True) for i in range(a.boards) for s in range(4)]
    rows=[]
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(d/"runtime"),json.loads(champ),graph)) as pool:
        for r in pool.map(job,work,chunksize=1):
            rows.append(r)
            if len(rows)%24==0:
                print(len(rows),"/",len(work),flush=True)
    z=a.output.with_suffix(".labels.json.gz")
    with z.open("wb") as out,gzip.GzipFile(filename="",fileobj=out,mode="wb",mtime=0) as outz:
        outz.write(json.dumps(rows,sort_keys=True,separators=(",",":")).encode())
    report=dict(seed=SEED,head=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                champion_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
                source_games=len(rows),tapes=TAPES,dataset_sha256=sha256(z.read_bytes()).hexdigest(),
                columns=["win","accept_events","confirmed_focal","confirmed_exact","net_cards","builds_before_next_lap","finish_turn"],
                panels={})
    for strict in (False,True):
        subset=[r for r in rows if r["strict"]==strict]
        counts=Counter()
        comparison=Counter()
        for r in subset:
            counts.update(r["counts"])
            for kind,opts in r["menus"].items():
                for idx,opt in enumerate(opts):
                    group=f'{kind}/'+("anchor" if not idx else f'counter-{sum(opt["action"][1][2])}' if kind=="incoming" else "economic")
                    stats=tuple(map(sum,zip(*opt["labels"])))
                    comparison[group+"/menus"]+=1
                    for j,key in enumerate(report["columns"][:-1]):
                        comparison[group+"/"+key]+=stats[j]
                    if idx:
                        comparison[group+"/paired_win_delta"]+=stats[0]-sum(x[0] for x in opts[0]["labels"])
                        comparison[group+"/paired_build_delta"]+=stats[5]-sum(x[5] for x in opts[0]["labels"])
        report["panels"]["strict" if strict else "ordinary"]=dict(counts=counts,comparison=comparison)
    save(a.output,report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
