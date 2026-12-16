"""Independent off-turn trade-retention activation and eight-turn replay."""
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
from train_trade_recipe_retention import candidates,init
from train_discard_horizon import seats_for
import validate_strong as standard

SEED=28053500
BOARDS=36


def lap(start,action,p):
    s=snapshot(start)
    g=s.game;t=g.turn
    s.advance(action)
    idx=len(g.events)
    for _ in range(1200):
        if g.turn>=t+8 or g.winner is not None:break
        bot,v=s.decision()
        try:
            move=bot.choose(v)
        except KeyError as e:
            if e.args==(19,) and type(getattr(bot,"bot",bot)).__name__=="PpoBot":return None
            raise
        s.advance(move)
    else:return None
    events=[e for e in g.events[idx:] if e.kind=="build" and e.data[0]==p and any(e.data[-1])]
    events_all=g.events[idx:]
    trades=[e.data[0] for e in events_all if e.kind=="trade" and p in (e.data[0].maker,e.data[0].target)]
    own_net=sum((sum(o.take)-sum(o.give))*(1 if o.maker==p else -1) for o in trades)
    return [len(trades),own_net,sum(e.data[1] for e in events_all if e.kind=="discard" and e.data[0]==p),
            len(events),g.winner]



def job(spec):
    i,p,base=spec
    seed=SEED+i
    strict=(i//6+p)%2==1
    s=Simulation(seed,seats_for(base,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    rng=Random(seed*4+p)
    counts=Counter()
    sample=None
    for _ in range(18000):
        g=s.game
        if g.winner is not None:break
        bot,v=s.decision()
        copy=deepcopy(bot) if (v.seat==p and v.phase=="main" and v.offer is not None and
                             v.offer.target==p and max(v.scores)<9) else None
        try:
            a=bot.choose(v)
        except KeyError as e:
            if e.args==(19,) and type(getattr(bot,"bot",bot)).__name__=="PpoBot":
                return {"seed":seed,"seat":p,"censored":True}
            raise
        if copy is not None and a.kind=="accept":
            counts["ordinary_menus"]+=1
            delta=sum(v.offer.give)-sum(v.offer.take)
            counts["accept_net_positive" if delta>0 else "accept_even" if delta==0 else "accept_net_negative"]+=1
            counts["accept_positive_w_size"]+=delta>0 and 5<=sum(v.hand)+delta<=12
            counts["accept_positive_w_scope"]+=delta>0 and 5<=sum(v.hand)+delta<=12 and v.scores[p]<8 and (p-v.turn%4)%4!=0
            acts=[a]
            for recipe in (False,True):
                shadow=deepcopy(copy)
                shadow.trade_recipe_retention=(recipe,5.)
                acts.append(shadow.choose(v))
                assert acts[-1] in v.actions and acts[-1].kind in ("accept","reject")
                k="recipe" if recipe else "nominal"
                counts[k+"_activated"]+=shadow.retention_info is not None
                counts[k+"_edits"]+=acts[-1]!=a
            if acts[1]!=acts[2]:
                counts["contrasts"]+=1
            if len(set(acts))>1:
                counts["any_edits"]+=1
                if rng.randrange(counts["any_edits"])==0:
                    sample=(snapshot(s),acts,v.turn)
        s.advance(a)
    else:return {"seed":seed,"seat":p,"censored":True}
    row={"seed":seed,"seat":p,"strict":strict,"counts":counts}
    if sample:
        s,acts,t=sample
        results={a:lap(s,a,p) for a in dict.fromkeys(acts)}
        row.update(sampled_turn=t,actions=[(a.kind,a.args) for a in acts],lap=[results[a] for a in acts])
    return row


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    docs=Path("docs")
    index={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    live=(docs/index[CONTROL]["path"]).read_bytes()
    if sha256(live).hexdigest()!=PIN:raise ValueError("Wrong incumbent")
    champ=json.loads(live)
    cfg=candidates(champ)["weight-5-recipe"]
    cfg["trade_recipe_retention"]={"recipe":False,"weight":0.}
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
    a.output.write_text(json.dumps({"seed":SEED,"boards":BOARDS,"arms":["live","nominal","recipe"],
        "lap_columns":["confirmed_own_trades","own_trade_net","discarded_cards","paid_points","winner"],
        "counts":tally,"lap_totals":totals,"rows":rows},separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
