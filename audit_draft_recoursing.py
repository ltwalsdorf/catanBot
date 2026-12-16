"""Observe the actual return-pick menu after original or edited first choices."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from fit_dense_value import CONTROL,PIN
from planning_draft_recoursing import rank_menu
from planning_snake import board_features,pair_value
from run import Simulation
from survey_midgame_branches import snapshot
from train_draft_recoursing import candidates,init
from train_discard_horizon import seats_for
import validate_strong as standard

SEED=27353500
BOARDS=72


def state(s,p):
    return s.game.phase=="setup_settlement" and s.game.actor==p


def replay(sim,p,first_action):
    s=snapshot(sim)
    s.advance(first_action)
    while not state(s,p):
        b,v=s.decision()
        s.advance(b.choose(v))
    b,v=s.decision()
    profiles=board_features(v.board)
    first=first_action.args[0]
    pool=[pair_value(profiles,first,q.args[0],b.lookahead) for q in v.actions if q.kind=="settlement"]
    selected=b.choose(v)
    s.advance(selected)
    return dict(best=max(pool),picked=pair_value(profiles,first,selected.args[0],b.lookahead),
                launch=s.game.players[p].cards,site=selected.args[0],menu_size=len(pool))


def job(spec):
    i,p,cfg=spec
    seed=SEED+i
    strict=(i//6+p)%2==1
    s=Simulation(seed,seats_for(cfg,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    while not state(s,p):
        b,v=s.decision()
        s.advance(b.choose(v))
    b,v=s.decision()
    before=snapshot(s)
    anchor=b.choose(v)
    moves=[anchor]
    forecasts=[]
    for re in (False,True):
        copy=snapshot(before)
        bb,vv=copy.decision()
        bb.draft_recoursing=(re,2.2)
        move=bb.choose(vv)
        assert move in vv.actions
        moves.append(move)
        if bb.recourse_info:
            assert bb.recourse_info[0]==anchor
            _,_,nom,alt,_,_=bb.recourse_info
            forecasts.append((nom,alt))
    cases={m:replay(s,p,m) for m in dict.fromkeys(moves)}
    return dict(seed=seed,seat=p,strict=strict,actions=[x.args[0] for x in moves],
                forecasts=forecasts,return_menus=[cases[m] for m in moves])


def summarize(rows):
    rows=[r for r in rows if r["forecasts"]]
    scores=[]
    for i,k in [(0,"nominal"),(0,"static"),(1,"dynamic")]:
        shifts=[(r["forecasts"][i][0] if k=="nominal" else
            .65*r["forecasts"][i][0]+.35*r["forecasts"][i][1])-r["return_menus"][0]["best"] for r in rows]
        scores.append(dict(label=k,mae=sum(map(abs,shifts))/max(1,len(shifts)),
                           mean_error=sum(shifts)/max(1,len(shifts))))
    return dict(supported=len(rows),forecasts=scores,
        static_edits=sum(r["actions"][0]!=r["actions"][1] for r in rows),
        dynamic_edits=sum(r["actions"][0]!=r["actions"][2] for r in rows),
        contrasts=sum(r["actions"][1]!=r["actions"][2] for r in rows),
        best_return_sums=[sum(r["return_menus"][i]["best"] for r in rows) for i in range(3)],
        picked_return_sums=[sum(r["return_menus"][i]["picked"] for r in rows) for i in range(3)])


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    docs=Path("docs");index={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    live=(docs/index[CONTROL]["path"]).read_bytes()
    if sha256(live).hexdigest()!=PIN:raise ValueError("Wrong incumbent")
    champ=json.loads(live)
    cfg=candidates(champ)["weight-2.2-dynamic"]
    cfg["draft_recoursing"]={"recourse":False,"weight":0.}
    graph=(docs/index["graph-imitation"]["path"]).read_bytes()
    with ProcessPoolExecutor(2,initializer=init,initargs=(str(docs/"runtime"),champ,graph)) as pool:
        rows=list(pool.map(job,((i,p,cfg) for i in range(BOARDS) for p in range(4)),chunksize=2))
    audit={"seed":SEED,"boards":BOARDS,"arms":["incumbent","static","dynamic"],"rows":rows,
           "all":summarize(rows),"ordinary":summarize([r for r in rows if not r["strict"]]),
           "strict":summarize([r for r in rows if r["strict"]])}
    print(audit["all"],flush=True)
    a.output.write_text(json.dumps(audit,sort_keys=True,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
