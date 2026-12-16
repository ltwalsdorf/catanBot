"""Independent paid-road activation and realized expansion replay."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from board import INCIDENT, settlement_site_open
from fit_dense_value import CONTROL,PIN
from run import Simulation
from planning_shared_corridor import paths,qualities
from planning_rival_road_detour import portfolio
from survey_midgame_branches import snapshot
from train_rival_road_detour import candidates,init
from train_discard_horizon import seats_for
import validate_strong as standard

SEED=26653500
BOARDS=24


def sites(g,p):
    return {i for i in range(len(g.buildings)) if settlement_site_open(g.buildings,i)
            and any(g.roads[e]==p for e in INCIDENT[i])}


def lap(start,action,p):
    s=snapshot(start)
    g=s.game;t=g.turn
    s.advance(action)
    opened=sites(g,p)
    removed=set()
    own=0
    other=0
    for _ in range(1200):
        if g.turn>=t+8 or g.winner is not None:break
        bot,v=s.decision()
        try:
            move=bot.choose(v)
        except KeyError as e:
            if e.args==(19,) and type(bot).__name__=="PpoBot":return None
            raise
        check=v.seat!=p and move.kind=="settlement"
        before=opened.intersection(sites(g,p)) if check else ()
        s.advance(move)
        if check:removed.update(before.difference(sites(g,p)))
        own+=v.seat==p and move.kind=="settlement"
        other+=v.seat!=p and move.kind=="settlement"
    else:return None
    return [len(opened),len(removed),own,other,g.winner]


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
            v.scores[p]<8 and sum(x.kind=="road" for x in v.actions)>=2 and
            not any(x.kind in ("city","settlement") for x in v.actions)) else None
        try:
            a=bot.choose(v)
        except KeyError as e:
            if e.args==(19,) and type(bot).__name__=="PpoBot":
                return {"seed":seed,"seat":p,"censored":True}
            raise
        if copy is not None and a.kind=="road":
            counts["road_menus"]+=1
            quality=qualities(v.board)
            rr=[paths(v.buildings,v.roads,q) for q in range(4) if q!=p and v.buildings.count((q,1))<5]
            def reroute(move):
                e=move.args[0]
                return any(portfolio(r,quality,e,True)>portfolio(r,quality,e,False)+1e-10 for r in rr)
            counts["some_portfolio_detour"]+=any(reroute(m) for m in v.actions if m.kind=="road")
            counts["anchor_portfolio_detour"]+=reroute(a)
            acts=[a]
            for detour in (False,True):
                shadow=deepcopy(copy)
                shadow.rival_road_detour=(detour,10.)
                acts.append(shadow.choose(v))
                assert acts[-1] in v.actions and acts[-1].kind=="road"
                counts[("detour" if detour else "nominal")+"_activated"]+=shadow.detour_info is not None
                counts[("detour" if detour else "nominal")+"_edits"]+=acts[-1]!=a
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
        row.update(sampled_turn=t,edges=[a.args[0] for a in acts],lap=[results[a] for a in acts])
    return row


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    docs=Path("docs")
    index={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    live=(docs/index[CONTROL]["path"]).read_bytes()
    if sha256(live).hexdigest()!=PIN:raise ValueError("Wrong incumbent")
    champ=json.loads(live)
    cfg=candidates(champ)["weight-10-detour"]
    cfg["rival_road_detour"]={"detour":False,"weight":0.}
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
    a.output.write_text(json.dumps({"seed":SEED,"boards":BOARDS,"arms":["live","nominal","detour"],
        "lap_columns":["initial_sites","rival_removed","own_paid_settlements","rival_paid_settlements","winner"],
        "counts":tally,"lap_totals":totals,"rows":rows},separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
