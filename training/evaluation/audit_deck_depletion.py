"""Fresh trajectories: score forecasts against a next-card label unavailable to the bot."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from math import log
from pathlib import Path

from fit_dense_value import CONTROL,PIN
from planning_deck_depletion import BASE,KINDS,composition,utilities
from run import Simulation
from train_deck_depletion import candidates,init
from train_discard_horizon import seats_for
import validate_strong as standard

SEED=27153500
BOARDS=48


def job(spec):
    i,p,cfg=spec
    seed=SEED+i
    strict=(i//6+p)%2==1
    s=Simulation(seed,seats_for(cfg,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    saved_turns=set()
    rows=[]
    for _ in range(20000):
        g=s.game
        if g.winner is not None:return dict(seed=seed,seat=p,strict=strict,rows=rows,winner=g.winner)
        bot,v=s.decision()
        study=(v.seat==p and v.phase=="main" and v.offer is None and
               v.development_remaining<=20 and sum(bot.spent.values())>=3 and
               v.scores[p]<8 and max(v.scores)<9 and any(x.kind=="buy" for x in v.actions) and
               not any(x.kind in ("city","settlement") for x in v.actions))
        shadow=deepcopy(bot) if study else None
        try:
            a=bot.choose(v)
        except KeyError as e:
            if e.args==(19,) and type(getattr(bot,"bot",bot)).__name__=="PpoBot":
                return dict(seed=seed,seat=p,strict=strict,censored=True)
            raise
        if study and v.turn not in saved_turns and a.kind in ("road","buy","bank","end"):
            moves=[]
            for public in (False,True):
                c=deepcopy(shadow)
                c.deck_depletion=(public,9.)
                alt=c.choose(v)
                assert alt in v.actions
                moves.append((alt,c.deck_info))
            if moves[1][1] is not None:
                saved_turns.add(v.turn)
                ours=Counter(k for k,_ in v.development)
                forecasts=[tuple(n/sum(BASE) for n in BASE),
                           composition(ours,bot.spent,False),composition(ours,bot.spent,True)]
                actual=KINDS.index(g.deck[-1]) # label only; never passed to choose()
                assert all(f[actual]>0 for f in forecasts)
                rows.append(dict(turn=v.turn,remaining=v.development_remaining,actual=KINDS[actual],
                    public_spent=dict(bot.spent),held=dict(ours),utility=utilities(v),
                    moves=[(x.kind,x.args) for x in (a,moves[0][0],moves[1][0])],
                    margins=[m[1][2] for m in moves],f=forecasts))
        s.advance(a)
    return dict(seed=seed,seat=p,strict=strict,censored=True)


def summarize(games):
    rows=[r for g in games for r in g.get("rows",[])]
    out=dict(games=len(games),censored=sum(bool(g.get("censored")) for g in games),menus=len(rows),
        own_edits=sum(r["moves"][0]!=r["moves"][1] for r in rows),
        public_edits=sum(r["moves"][0]!=r["moves"][2] for r in rows),
        contrasts=sum(r["moves"][1]!=r["moves"][2] for r in rows),metrics=[])
    for i in range(3):
        scores=[(r["f"][i],KINDS.index(r["actual"]),r["utility"]) for r in rows]
        out["metrics"].append(dict(log_loss=sum(-log(f[k]) for f,k,_ in scores)/max(1,len(scores)),
            brier=sum(sum((p-(j==k))**2 for j,p in enumerate(f)) for f,k,_ in scores)/max(1,len(scores)),
            utility_mse=sum((sum(p*u for p,u in zip(f,utility))-utility[k])**2
                            for f,k,utility in scores)/max(1,len(scores))))
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    docs=Path("docs")
    index={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    live=(docs/index[CONTROL]["path"]).read_bytes()
    if sha256(live).hexdigest()!=PIN:raise ValueError("Wrong incumbent")
    champ=json.loads(live)
    cfg=candidates(champ)["weight-9-public"]
    cfg["deck_depletion"]={"public":False,"weight":0.}
    graph=(docs/index["graph-imitation"]["path"]).read_bytes()
    with ProcessPoolExecutor(2,initializer=init,initargs=(str(docs/"runtime"),champ,graph)) as pool:
        games=list(pool.map(job,((i,p,cfg) for i in range(BOARDS) for p in range(4)),chunksize=2))
    audit={"seed":SEED,"boards":BOARDS,"forecasts":["standard","own_only","public_plus_own"],
           "all":summarize(games),"ordinary":summarize([g for g in games if not g["strict"]]),
           "strict":summarize([g for g in games if g["strict"]]),"games":games}
    print(audit["all"],flush=True)
    a.output.write_text(json.dumps(audit,sort_keys=True,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
