"""Separate natural paid-menu support from heuristic-gap exclusion."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from collect_search_teacher import init
from fit_dense_value import CONTROL,PIN
from run import Simulation
import train_discard_horizon as core
from train_direct_build_rank import GOALS,PAID,locked
from train_planning_v2 import save
import validate_strong as standard


def coverage(args):
    seed,i,seat,strict=args
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,seat,standard.ORDERS[i%6],strict),
                   resource_observers=True)
    seen=set()
    for _ in range(20000):
        if sim.game.winner is not None:
            return strict,sorted(seen)
        b,v=sim.decision()
        pre=bool(getattr(b,"cert_queue",()))
        a=b.choose(v)
        if (v.seat==seat and v.turn>=10 and v.phase=="main" and v.offer is None and
            not pre and not locked(b) and 3<=v.scores[seat]<=7 and max(v.scores)<9 and
            a.kind in PAID and a in v.actions):
            for goal in GOALS:
                pool=[j for j in v.actions if j.kind in PAID and j.kind!=a.kind and goal in (j.kind,a.kind)]
                if not pool:continue
                top=max(b.score(v,j) for j in pool)
                gap=b.score(v,a)-top
                seen.add(goal+":legal_cross_family")
                if gap<=5.5:seen.add(goal+":within_gap")
                if any(j.kind not in GOALS for j in pool):
                    seen.add(goal+":nonpoint_offered")
                    if a.kind==goal and b.score(v,a)-max(b.score(v,j) for j in pool if j.kind not in GOALS)<=5.5:
                        seen.add(goal+":nonpoint_in_gap")
                if a.kind not in GOALS:seen.add(goal+":nonpoint_incumbent")
        sim.advance(a)
    raise RuntimeError("Incomplete source game")


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--seed",type=int,default=32552000)
    p.add_argument("--boards",type=int,default=24)
    a=p.parse_args()
    if not 0<a.boards<1000 or a.boards%6:p.error("need full order blocks")
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    champ=(docs/cat[CONTROL]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=PIN:raise ValueError("Wrong champion")
    with ProcessPoolExecutor(7,initializer=init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as p:
        entries=list(p.map(coverage,[(a.seed+i,i,s,r) for i in range(a.boards)
                            for r in (False,True) for s in range(4)]))
    summary={k:dict(sorted(Counter(x for s,keys in entries if s==mode for x in keys).items()))
             for k,mode in (("ordinary",False),("strict",True))}
    save(a.output,dict(seed=a.seed,boards=a.boards,source_games_per_regime=a.boards*4,
                       counts_games_with_at_least_one=True,counts=summary))


if __name__=="__main__":
    main()
