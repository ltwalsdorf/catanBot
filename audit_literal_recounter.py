"""Audit actual confirmed transfers off source negotiations, not quote recommendations."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from fit_dense_value import CONTROL,PIN
from planning_literal_recounter import quote_terms
from run import Simulation
from survey_midgame_branches import snapshot
from train_literal_recounter import candidates,init
from train_discard_horizon import seats_for
import validate_strong as standard

BAND=26253500
BOARDS=36


def close(start,a,p,shadow=None):
    s=snapshot(start)
    if shadow is not None:
        s.bots[p]=deepcopy(shadow)
        s.observers=[(q,s.bots[q].observe if q==p else observer) for q,observer in s.observers]
    idx=len(s.game.events)
    s.advance(a)
    for _ in range(16):
        if s.game.offer is None:break
        b,v=s.decision()
        s.advance(b.choose(v))
    else:return None
    for e in s.game.events[idx:]:
        if e.kind=="trade":
            q=e.data[0]
            paid,got=(q.give,q.take) if q.maker==p else (q.take,q.give)
            return [True,sum(paid),sum(got),q.maker,q.target,"trade"]
    return [False,0,0,None,None,s.actions[-1].kind]


def job(spec):
    i,p,cfg=spec
    seed=BAND+i
    s=Simulation(seed,seats_for(cfg,seed,p,standard.ORDERS[i%6]),resource_observers=True)
    rng=Random(seed*4+p)
    counts=Counter();sample=None
    for _ in range(18000):
        if s.game.winner is not None:break
        bot,v=s.decision()
        clone=deepcopy(bot) if (v.seat==p and v.offer and bot.original and bot.counter_seen and
            sum(v.offer.take) in (2,3) and v.offer.target==p and max(v.scores)<8) else None
        try:
            a=bot.choose(v)
        except KeyError as e:
            if e.args==(19,) and type(bot).__name__=="PpoBot":return {"seed":seed,"seat":p,"censored":True}
            raise
        if clone is not None and a.kind in ("reject","accept"):
            counts["incoming_premiums"]+=1
            orig=clone.original
            if quote_terms(orig,v.offer,v.hand,False):
                counts["literal_candidates"]+=1
                counts["three_cards"]+=sum(v.offer.take)==3
                acts=[a];copies=[None]
                for con in (False,True):
                    sh=deepcopy(clone)
                    sh.literal_recounter=(con,.12)
                    move=sh.choose(v)
                    s.game.validate(move)
                    counts[("concession" if con else "repeat")+"_edits"]+=move!=a
                    acts.append(move);copies.append(sh)
                counts["contrasts"]+=acts[1]!=acts[2]
                if len(set(acts))>1:
                    counts["edited"]+=1
                    if rng.randrange(counts["edited"])==0:
                        sample=(snapshot(s),acts,copies,v.turn)
        s.advance(a)
    else:return {"seed":seed,"seat":p,"censored":True}
    row={"seed":seed,"seat":p,"counts":counts}
    if sample:
        st,acts,sh,t=sample
        row.update(turn=t,actions=[[a.kind,a.args] for a in acts],
                   results=[close(st,a,p,b) for a,b in zip(acts,sh)])
    return row


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    docs=Path("docs")
    index={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    live=(docs/index[CONTROL]["path"]).read_bytes()
    if sha256(live).hexdigest()!=PIN:raise ValueError("Wrong incumbent")
    champ=json.loads(live)
    cfg=candidates(champ)["weight-0.12-concession"]
    cfg["literal_recounter"]={"concession":False,"floor":0.}
    graph=(docs/index["graph-imitation"]["path"]).read_bytes()
    with ProcessPoolExecutor(6,initializer=init,initargs=(str(docs/"runtime"),champ,graph)) as pool:
        rows=list(pool.map(job,((i,p,cfg) for i in range(BOARDS) for p in range(4)),chunksize=2))
    counts=Counter();totals=[[0,0,0] for _ in range(3)];terminal=[Counter() for _ in range(3)]
    for row in rows:
        counts["censored"]+=bool(row.get("censored"));counts.update(row.get("counts",{}))
        if "results" not in row:continue
        counts["sampled"]+=1
        if not all(x is not None for x in row["results"]):continue
        counts["complete"]+=1
        for i,z in enumerate(row["results"]):
            for k in range(3):totals[i][k]+=z[k]
            terminal[i][z[-1]]+=1
    a.output.write_text(json.dumps({"seed":BAND,"boards":BOARDS,"arms":["live","repeat","concession"],
        "columns":["deals","paid","received"],"totals":totals,"terminal":terminal,"counts":counts,"rows":rows},separators=(",",":"))+"\n")
    print(counts,totals,terminal)


if __name__=="__main__":main()
