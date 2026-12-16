"""Independent activation and actual immediate next-roll payout replay."""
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
from planning_bank_externality import trade,expected
from simulator import bank_rate
from survey_midgame_branches import snapshot
from train_bank_externality import candidates,init
from train_discard_horizon import seats_for
import validate_strong as standard

SEED=25853500
BOARDS=24


def lap(start,action,p):
    s=snapshot(start)
    g=s.game
    s.advance(action)
    points=0
    for _ in range(1200):
        if g.winner is not None:return [0,0,0,points,g.winner]
        bot,v=s.decision()
        try:
            move=bot.choose(v)
        except KeyError as e:
            if e.args==(19,) and type(bot).__name__=="PpoBot":return None
            raise
        n=len(g.events)
        s.advance(move)
        points+=v.seat==p and move.kind in ("city","settlement")
        rolls=[e.data[1] for e in g.events[n:] if e.kind=="roll"]
        if rolls:
            gains=[0]*4
            for e in g.events[n:]:
                if e.kind=="gain":gains[e.data[0]]+=sum(e.data[1])
            return [rolls[0],gains[p],sum(gains)-gains[p],points,g.winner]
    return None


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
        copy=deepcopy(bot) if (v.seat==p and v.phase=="main" and v.offer is None and
            v.scores[p]<8 and sum(x.kind=="bank" for x in v.actions)>=2 and
            min(v.bank)<=7) else None
        try:
            a=bot.choose(v)
        except KeyError as e:
            if e.args==(19,) and type(bot).__name__=="PpoBot":
                return {"seed":seed,"seat":p,"censored":True}
            raise
        if copy is not None and a.kind=="bank":
            counts["bank_menus"]+=1
            def receipts(move):
                pay,take=move.args
                rate=bank_rate(v.board.ports,v.buildings,p,pay)
                _,stock=trade(v.hand,v.bank,pay,take,rate)
                return expected(v.board,v.buildings,stock,v.robber)
            ref=receipts(a)
            variants=[receipts(y) for y in v.actions if y.kind=="bank" and y!=a]
            counts["some_own_payout_difference"]+=any(s[p]!=ref[p] for s in variants)
            counts["some_rival_payout_difference"]+=any(
                any(s[q]!=ref[q] for q in range(4) if q!=p) for s in variants)
            acts=[a]
            for relative in (False,True):
                shadow=deepcopy(copy)
                shadow.bank_externality=(relative,10.)
                acts.append(shadow.choose(v))
                assert acts[-1] in v.actions and acts[-1].kind=="bank"
                counts[("relative" if relative else "own")+"_activated"]+=shadow.bank_info is not None
                counts[("relative" if relative else "own")+"_edits"]+=acts[-1]!=a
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
        row.update(sampled_turn=t,terms=[a.args for a in acts],lap=[results[a] for a in acts])
    return row


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    docs=Path("docs")
    index={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    live=(docs/index[CONTROL]["path"]).read_bytes()
    if sha256(live).hexdigest()!=PIN:raise ValueError("Wrong incumbent")
    champ=json.loads(live)
    cfg=candidates(champ)["weight-10-relative"]
    cfg["bank_externality"]={"relative":False,"weight":0.}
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
            for k in range(1,4):totals[j][k]+=vals[k]
    print(dict(tally),totals)
    a.output.write_text(json.dumps({"seed":SEED,"boards":BOARDS,"arms":["live","own","relative"],
        "lap_columns":["roll","own_gain","rival_gain","own_paid_points_before_roll","winner"],
        "counts":tally,"lap_totals":totals,"rows":rows},separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
