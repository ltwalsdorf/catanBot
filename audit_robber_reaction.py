"""Check public next-move prediction and paired same-tile outcome support."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from fit_dense_value import CONTROL,PIN
from run import Simulation
from survey_midgame_branches import snapshot
from train_discard_horizon import seats_for
from train_robber_reaction import candidates,init
import validate_strong as standard

SEED=27453500
BOARDS=36


def choose(sim):
    b,v=sim.decision()
    try:return b,v,b.choose(v)
    except KeyError as e:
        if e.args==(19,) and type(getattr(b,"bot",b)).__name__=="PpoBot":return b,v,None
        raise


def replay(sim,p,a):
    s=snapshot(sim)
    start=s.game.turn
    s.advance(a)
    start_events=len(s.game.events)
    for _ in range(500):
        if s.game.turn>=start+12 or s.game.winner is not None:
            events=s.game.events[start_events:]
            return dict(losses=sum(e.kind=="steal" and e.data[1]==p for e in events),
                        hits_from_initial_victim=sum(e.kind=="steal" and e.data==(a.args[1],p) for e in events),
                        winner=s.game.winner)
        _,_,a0=choose(s)
        if a0 is None:return None
        s.advance(a0)
    return None


def job(spec):
    i,p,cfg=spec
    seed=SEED+i
    strict=(i//6+p)%2==1
    s=Simulation(seed,seats_for(cfg,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    rng=Random(seed*4+p)
    tally=Counter();observations=[];sample=None
    for _ in range(20000):
        g=s.game
        if g.winner is not None:break
        old,v=s.decision()
        examine=(v.seat==p and v.phase=="robber" and v.turn>=20 and max(v.scores)<9)
        shadow=deepcopy(old) if examine else None
        bot,v,a=choose(s)
        if a is None:return dict(seed=seed,seat=p,strict=strict,censored=True)
        ledger=s.bots[p].reaction
        if a.kind=="robber" and v.seat!=p:
            q=v.seat;when=ledger.pending.get(q)
            hot=when is not None and ledger.turn-when<=12
            hit=a.args[1]==p
            model=ledger.model(q)
            tally["hot" if hot else "calm"]+=1
            tally["hot_hit" if hot else "calm_hit"]+=hit
            if model:
                base,quiet,later=model
                observations.append([q,hot,hit,base,later if hot else quiet])
        if examine and a.kind=="robber" and a.args[1] is not None:
            same=[x for x in v.actions if x.kind=="robber" and x.args[0]==a.args[0] and x.args[1] is not None]
            tally["same_tile_menus"]+=len(same)>1
            alts=[a]
            for history in (False,True):
                sh=deepcopy(shadow)
                sh.robber_reaction=(history,10.)
                alt=sh.choose(v)
                assert alt in v.actions and alt.args[0]==a.args[0]
                alts.append(alt)
                k="history" if history else "fixed"
                tally[k+"_eligible"]+=sh.reaction_info is not None
                tally[k+"_edits"]+=alt!=a
            tally["matched_contrasts"]+=alts[1]!=alts[2]
            if len(set(alts))>1:
                tally["edited_menus"]+=1
                if rng.randrange(tally["edited_menus"])==0:sample=(snapshot(s),alts)
        s.advance(a)
    else:return dict(seed=seed,seat=p,strict=strict,censored=True)
    ans=dict(seed=seed,seat=p,strict=strict,tally=tally,observations=observations)
    if sample is not None:
        start,moves=sample
        outcomes={a:replay(start,p,a) for a in set(moves)}
        ans["moves"]=[a.args for a in moves]
        ans["replay"]=[outcomes[a] for a in moves]
    return ans


def summary(rows):
    counts=Counter();samples=[]
    for row in rows:
        counts.update(row.get("tally",{}))
        counts["censored"]+=bool(row.get("censored"))
        samples.extend(row.get("observations",[]))
    usable=[r["replay"] for r in rows if "replay" in r and all(x is not None for x in r["replay"])]
    return dict(counts=counts,predictions=len(samples),
        brier=[sum((r[j]-r[2])**2 for r in samples)/max(1,len(samples)) for j in (3,4)],
        replay_count=len(usable),replay_losses=[sum(r[j]["losses"] for r in usable) for j in range(3)],
        replay_from_initial=[sum(r[j]["hits_from_initial_victim"] for r in usable) for j in range(3)])


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    docs=Path("docs");index={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    live=(docs/index[CONTROL]["path"]).read_bytes()
    if sha256(live).hexdigest()!=PIN:raise ValueError("Wrong incumbent")
    champ=json.loads(live)
    cfg=candidates(champ)["weight-10-history"]
    cfg["robber_reaction"]={"history":False,"weight":0.}
    graph=(docs/index["graph-imitation"]["path"]).read_bytes()
    with ProcessPoolExecutor(2,initializer=init,initargs=(str(docs/"runtime"),champ,graph)) as pool:
        rows=list(pool.map(job,((i,p,cfg) for i in range(BOARDS) for p in range(4)),chunksize=2))
    au=dict(seed=SEED,boards=BOARDS,rows=rows,all=summary(rows),
            ordinary=summary([r for r in rows if not r["strict"]]),
            strict=summary([r for r in rows if r["strict"]]),arms=["incumbent","fixed","history"])
    print(au["all"],flush=True)
    a.output.write_text(json.dumps(au,sort_keys=True,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
