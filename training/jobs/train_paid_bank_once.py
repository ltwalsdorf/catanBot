"""Prospective whole-game replication of one frozen Ch369 paid bank intervention."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
from subprocess import check_output

from simulator import Action
from train_expert_disagreement import locked
from train_planning_v2 import ci,save
import train_realized_project_aux_rank as frozen

p,c=frozen.p,frozen.c
MIN_GAIN=.015


def terminal(s,seat):
    for _ in range(20000):
        if s.game.winner is not None:
            return [int(s.game.winner==seat),s.game.turn]
        bot,v=s.decision()
        s.advance(bot.choose(v))
    raise ValueError("Nonterminal game")


def play(args):
    seed,order,seat,strict=args
    sim=c.source(*args)
    # Separate common dice from all non-dice random effects for the entire game.
    dice_key=(seed*4+seat)^0xE7185
    sim.game.dice=iter(tuple(islice(p.prior.dice(dice_key),20000)))
    for i in range(20000):
        if sim.game.winner is not None:
            done=[int(sim.game.winner==seat),sim.game.turn]
            return dict(seed=seed,order=order,seat=seat,strict=strict,step=None,direction=None,outcomes=[done,done])
        bot,v=sim.decision()
        was=locked(bot)
        a=bot.choose(v)
        q=frozen.menu(bot,v,a,i) if v.seat==seat and not was and not locked(bot) else None
        if q is None:
            sim.advance(a)
            continue
        alt=deepcopy(sim,p.prior.memory(sim))
        k,m=q["actions"][1]
        sim.advance(a)
        alt.advance(Action(k,tuple(m)))
        return dict(seed=seed,order=order,seat=seat,strict=strict,step=i,direction=q["direction"],
                    actions=q["actions"],outcomes=[terminal(sim,seat),terminal(alt,seat)])
    raise ValueError("No terminal source")


def stats(rows,seed):
    out={}
    for strict in (False,True):
        games=[r for r in rows if r["strict"]==strict]
        boards={}
        directions={}
        for r in games:
            a,b=[x[0] for x in r["outcomes"]]
            boards.setdefault(r["seed"],[]).append(b-a)
            g=directions.setdefault(r["direction"] or "no override",Counter())
            g.update(games=1,incumbent=a,alternate=b)
        effects=[sum(z)/len(z) for z in boards.values()]
        parts=[sum(sum(z) for s,z in boards.items() if ((s-seed)//6)%2==h) for h in (0,1)]
        a,b=[sum(r["outcomes"][i][0] for r in games) for i in (0,1)]
        out["strict" if strict else "ordinary"]=dict(n=len(games),incumbent=a,alternate=b,
                   gain=(b-a)/len(games),lo_hi=ci(effects),balanced_halves=parts,directions=directions)
    return out


def passes(r):
    o,s=r["ordinary"],r["strict"]
    return o["gain"]>=MIN_GAIN and o["lo_hi"][0]>0 and min(o["balanced_halves"])>0 and s["gain"]>=0


def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument("--output",type=Path,required=True)
    a.add_argument("--seed",type=int,default=38947000)
    a.add_argument("--boards",type=int,default=108)
    a.add_argument("--workers",type=int,default=7)
    a=a.parse_args()
    if a.boards<12 or a.boards%12:
        raise ValueError("Require balanced six-order blocks in both halves")
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_bytes())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (p.prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=p.prior.PIN:
        raise ValueError("Incorrect incumbent")
    m=dict(seed=a.seed,boards=a.boards,minimum_gain=MIN_GAIN,source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
           rule_sha256=sha256(Path(frozen.__file__).read_bytes()).hexdigest(),
           simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
           champion_sha256=p.prior.PIN,graph_sha256=sha256(graph).hexdigest(),
           base=check_output(["git","rev-parse","HEAD"],text=True).strip())
    tasks=((a.seed+i,i%6,j,s) for i in range(a.boards) for j in range(4) for s in (False,True))
    rows=[]
    with ProcessPoolExecutor(a.workers,initializer=p.prior.init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for idx,r in enumerate(pool.map(play,tasks),1):
            rows.append(r)
            if idx%96==0:
                print("games",idx,flush=True)
    result=stats(rows,a.seed)
    raw=c.write_raw(a.output.with_suffix(".games.json.gz"),rows)
    save(a.output,dict(meta=m,games_sha256=raw,results=result,diagnostic_pass=passes(result)))
    print(result,flush=True)


if __name__=="__main__":
    main()
