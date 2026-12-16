"""Independent setup activation and first-12-turn replay."""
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
from simulator import available_road_sites
from planning_setup_chokepoint import routes_after
from survey_midgame_branches import snapshot
from train_setup_chokepoint import candidates,init
from train_discard_horizon import seats_for
import validate_strong as standard

SEED=25953500
BOARDS=24


def sites(g,p):
    return {i for i in range(len(g.buildings)) if settlement_site_open(g.buildings,i)
            and any(g.roads[e]==p for e in INCIDENT[i])}


def lap(start,action,p):
    s=snapshot(start)
    g=s.game
    s.advance(action)
    idx=len(g.events)
    for _ in range(1200):
        if g.turn>=12 or g.winner is not None:break
        bot,v=s.decision()
        try:
            move=bot.choose(v)
        except KeyError as e:
            if e.args==(19,) and type(bot).__name__=="PpoBot":return None
            raise
        s.advance(move)
    else:return None
    events=[e for e in g.events[idx:] if e.kind=="build" and e.data[0]==p and any(e.data[-1])]
    own_sett=sum(e.data[1]=="settlement" for e in events)
    roads=sum(e.data[1]=="road" for e in events)
    return [len(sites(g,p)),own_sett,roads,sum(e.data[1]=="city" for e in events),g.winner]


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
        copy=deepcopy(bot) if (v.seat==p and v.phase=="setup_road" and v.offer is None and
            v.scores[p]<8 and sum(x.kind=="road" for x in v.actions)>=2 ) else None
        try:
            a=bot.choose(v)
        except KeyError as e:
            if e.args==(19,) and type(bot).__name__=="PpoBot":
                return {"seed":seed,"seat":p,"censored":True}
            raise
        if copy is not None and a.kind=="road":
            counts["road_menus"]+=1
            b,r=v.buildings,v.roads
            opened={q for q in range(len(b)) if settlement_site_open(b,q)}
            rival={e for q in range(4) if q!=p for e in available_road_sites(b,r,q)}
            def threatened(move):
                _,routes=routes_after(b,r,p,move.args[0],opened)
                return any(len(z)==1 and not z.isdisjoint(rival) for z in routes.values())
            counts["some_edge_exposure"]+=any(threatened(y) for y in v.actions if y.kind=="road")
            counts["anchor_edge_exposure"]+=threatened(a)
            acts=[a]
            for robust in (False,True):
                shadow=deepcopy(copy)
                shadow.setup_chokepoint=(robust,5.)
                acts.append(shadow.choose(v))
                assert acts[-1] in v.actions and acts[-1].kind=="road"
                counts[("robust" if robust else "nominal")+"_activated"]+=shadow.setup_info is not None
                counts[("robust" if robust else "nominal")+"_edits"]+=acts[-1]!=a
            if acts[1]!=acts[2]:
                counts["contrasts"]+=1
            if len(set(acts))>1:
                counts["any_edits"]+=1
                if rng.randrange(counts["any_edits"])==0:
                    sample=(snapshot(s),acts,sum(x is not None and x[0]==p for x in v.buildings))
        s.advance(a)
    else:return {"seed":seed,"seat":p,"censored":True}
    row={"seed":seed,"seat":p,"counts":counts}
    if sample:
        s,acts,t=sample
        results={a:lap(s,a,p) for a in dict.fromkeys(acts)}
        row.update(sampled_draft_pick=t,edges=[a.args[0] for a in acts],lap=[results[a] for a in acts])
    return row


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    docs=Path("docs")
    index={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    live=(docs/index[CONTROL]["path"]).read_bytes()
    if sha256(live).hexdigest()!=PIN:raise ValueError("Wrong incumbent")
    champ=json.loads(live)
    cfg=candidates(champ)["weight-5-robust"]
    cfg["setup_chokepoint"]={"robust":False,"weight":0.}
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
    a.output.write_text(json.dumps({"seed":SEED,"boards":BOARDS,"arms":["live","nominal","robust"],
        "lap_columns":["sites_after_12","own_paid_settlements","own_paid_roads","own_paid_cities","winner"],
        "counts":tally,"lap_totals":totals,"rows":rows},separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
