"""Independent pre-roll Knight activation with one-turn replay."""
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
from train_knight_roll_boundary import candidates,init
from train_discard_horizon import seats_for
import validate_strong as standard

SEED=26353500
BOARDS=24


def lap(start,action,p):
    s=snapshot(start)
    g=s.game;t=g.turn
    idx=len(g.events)
    s.advance(action)
    for _ in range(1200):
        if g.turn>=t+1 or g.winner is not None:break
        bot,v=s.decision()
        try:
            move=bot.choose(v)
        except KeyError as e:
            if e.args==(19,) and type(bot).__name__=="PpoBot":return None
            raise
        s.advance(move)
    else:return None
    events=[e for e in g.events[idx:] if e.kind=="build" and e.data[0]==p and any(e.data[-1])]
    payout=sum(sum(e.data[1]) for e in g.events[idx:] if e.kind=="gain" and e.data[0]==p)
    loss=sum(e.data[1] for e in g.events[idx:] if e.kind=="discard" and e.data[0]==p)
    return [payout,sum(e.data[1]=="settlement" for e in events),
            sum(e.data[1]=="city" for e in events),
            loss,g.winner]


def job(spec):
    i,p,base=spec
    seed=SEED+i
    s=Simulation(seed,seats_for(base,seed,p,standard.ORDERS[i%6]),resource_observers=True)
    rng=Random(seed*4+p)
    counts=Counter()
    sample=None
    for _ in range(18000):
        g=s.game
        if g.winner is not None:break
        bot,v=s.decision()
        copy=deepcopy(bot) if (v.seat==p and v.phase=="roll" and
            v.scores[p]<8 and any(x.kind=="knight" for x in v.actions) ) else None
        try:
            a=bot.choose(v)
        except KeyError as e:
            if e.args==(19,) and type(bot).__name__=="PpoBot":
                return {"seed":seed,"seat":p,"censored":True}
            raise
        if copy is not None and a.kind=="knight":
            counts["knight_menus"]+=1
            acts=[a]
            for exact in (False,True):
                shadow=deepcopy(copy)
                shadow.knight_roll_boundary=(exact,28.)
                acts.append(shadow.choose(v))
                assert acts[-1] in v.actions and acts[-1].kind in ("knight","roll")
                counts[("exact" if exact else "nominal")+"_activated"]+=shadow.roll_boundary_info is not None
                if shadow.roll_boundary_info is not None:
                    _,_,hand,margin,headroom=shadow.roll_boundary_info
                    tag="exact" if exact else "nominal"
                    counts[tag+"_negative_forecasts"]+=margin<0
                    counts[tag+"_negative_at_seven"]+=margin<0 and hand==7
                    counts[tag+"_minimum_score_margin_not_cleared"]+=margin<0 and -28*margin<=headroom+.025
                    if exact:counts["exact_activated_at_seven"]+=hand==7
                counts[("exact" if exact else "nominal")+"_edits"]+=acts[-1]!=a
            if acts[1]!=acts[2]:
                counts["contrasts"]+=1
            if len(set(acts))>1:
                counts["any_edits"]+=1
                if rng.randrange(counts["any_edits"])==0:
                    sample=(snapshot(s),acts,v.turn)
        s.advance(a)
    else:return {"seed":seed,"seat":p,"censored":True}
    row={"seed":seed,"seat":p,"counts":counts}
    if sample:
        s,acts,t=sample
        results={a:lap(s,a,p) for a in dict.fromkeys(acts)}
        row.update(sampled_turn=t,first_actions=[a.kind for a in acts],lap=[results[a] for a in acts])
    return row


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    docs=Path("docs")
    index={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    live=(docs/index[CONTROL]["path"]).read_bytes()
    if sha256(live).hexdigest()!=PIN:raise ValueError("Wrong incumbent")
    champ=json.loads(live)
    cfg=candidates(champ)["weight-28-exact"]
    cfg["knight_roll_boundary"]={"exact":False,"weight":0.}
    graph=(docs/index["graph-imitation"]["path"]).read_bytes()
    with ProcessPoolExecutor(6,initializer=init,initargs=(str(docs/"runtime"),champ,graph)) as pool:
        rows=list(pool.map(job,((i,p,cfg) for i in range(BOARDS) for p in range(4)),chunksize=2))
    tally=Counter()
    for row in rows:
        tally["censored"]+=bool(row.get("censored"))
        tally.update(row.get("counts",{}))
    totals=[[0]*4 for _ in range(3)]
    for row in rows:
        if "lap" not in row:continue
        tally["sampled"]+=1
        if not all(x is not None for x in row["lap"]):continue
        tally["complete_lap"]+=1
        for j,vals in enumerate(row["lap"]):
            for k in range(4):totals[j][k]+=vals[k]
    print(dict(tally),totals)
    a.output.write_text(json.dumps({"seed":SEED,"boards":BOARDS,"arms":["live","nominal","exact"],
        "lap_columns":["own_payout","own_paid_settlements","own_paid_cities","own_discard","winner"],
        "counts":tally,"lap_totals":totals,"rows":rows},separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
