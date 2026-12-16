"""Independent paid-road port-option audit and eight-turn replay."""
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
from simulator import bank_rate
from survey_midgame_branches import snapshot
from train_road_port_option import candidates,init
from train_discard_horizon import seats_for
import validate_strong as standard

SEED=27653500
BOARDS=36


def lap(start,action,p):
    s=snapshot(start)
    g=s.game;t=g.turn
    old=tuple(bank_rate(g.board.ports,g.buildings,p,r) for r in range(5))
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
    payout=sum(sum(e.data[1]) for e in g.events[idx:] if e.kind=="gain" and e.data[0]==p)
    new_discount=sum(e.kind=="bank_trade" and e.data[0]==p and sum(e.data[1])<old[next(i for i,n in enumerate(e.data[1]) if n)] for e in g.events[idx:])
    return [payout,sum(e.data[1]=="settlement" for e in events),
            sum(e.data[1]=="city" for e in events),
            sum(e.kind=="buy" and e.data[0]==p for e in g.events[idx:]),new_discount,g.winner]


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
        copy=deepcopy(bot) if (v.seat==p and v.phase=="main" and v.offer is None and
            v.scores[p]<8 and max(v.scores)<9 and
            not any(x.kind in ("city","settlement") for x in v.actions)) else None
        try:
            a=bot.choose(v)
        except KeyError as e:
            if e.args==(19,) and type(getattr(bot,"bot",bot)).__name__=="PpoBot":
                return {"seed":seed,"seat":p,"censored":True}
            raise
        if copy is not None and a.kind=="road":
            counts["ordinary_menus"]+=1
            acts=[a]
            for unlock in (False,True):
                shadow=deepcopy(copy)
                shadow.road_port_option=(unlock,8.)
                acts.append(shadow.choose(v))
                assert acts[-1] in v.actions and acts[-1].kind=="road"
                key="acquired" if unlock else "frozen"
                counts[key+"_activated"]+=shadow.road_port_info is not None
                counts[key+"_edits"]+=acts[-1]!=a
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
    cfg=candidates(champ)["weight-8-acquired"]
    cfg["road_port_option"]={"unlock":False,"weight":0.}
    graph=(docs/index["graph-imitation"]["path"]).read_bytes()
    with ProcessPoolExecutor(6,initializer=init,initargs=(str(docs/"runtime"),champ,graph)) as pool:
        rows=list(pool.map(job,((i,p,cfg) for i in range(BOARDS) for p in range(4)),chunksize=2))
    tally=Counter()
    for row in rows:
        tally["censored"]+=bool(row.get("censored"))
        tally.update(row.get("counts",{}))
    totals=[[0]*5 for _ in range(3)]
    for row in rows:
        if "lap" not in row:continue
        tally["sampled"]+=1
        if not all(x is not None for x in row["lap"]):continue
        tally["complete_lap"]+=1
        for j,vals in enumerate(row["lap"]):
            for k in range(5):totals[j][k]+=vals[k]
    print(dict(tally),totals)
    a.output.write_text(json.dumps({"seed":SEED,"boards":BOARDS,"arms":["live","frozen","acquired"],
        "lap_columns":["own_payout","own_paid_settlements","own_paid_cities","own_buys","discounted_bank_trades","winner"],
        "counts":tally,"lap_totals":totals,"rows":rows},separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
