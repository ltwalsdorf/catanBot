"""Audit opening branch survival on independent boards."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from dataclasses import replace
from planning_port_branch import branch, board_features
from hashlib import sha256
import json
from pathlib import Path

from board import EDGES, TOUCHES
from fit_dense_value import CONTROL, PIN
from planning_first_port_road import options
from simulator import bank_rate
from run import Simulation
import train_discard_horizon as core
from train_port_branch import init
import validate_strong as standard

SEED=29755500
BOARDS=48

def network(g,p,site):
    reached={site}
    update=True
    while update:
        update=False
        for e,owner in enumerate(g.roads):
            if owner!=p:continue
            for x,y in (EDGES[e],EDGES[e][::-1]):
                if (x in reached and y not in reached and
                        (g.buildings[x] is None or g.buildings[x][0]==p)):
                    reached.add(y); update=True
    return reached

def job(arms,spec):
    i,seat=spec
    seed=SEED+i
    strict=(i//6+seat)%2==1
    data={}
    for name,cfg in arms.items():
        sim=Simulation(seed,core.seats_for(cfg,seed,seat,standard.ORDERS[i%6],strict),resource_observers=True)
        g=sim.game
        road=None; anchor=None; second=None; d=None
        first_port=None; first_paid_port=None; first_route_port=None; harbor_use=None
        actual_branch=None; first_specialized=None; first_specialized_use=None; paired_supply=None
        ports={x:k for a,b,k in g.board.ports for x in (a,b)}
        for _ in range(20000):
            if g.winner is not None:break
            b,v=sim.decision()
            try:
                a=b.choose(v)
            except KeyError as e:
                if e.args==(19,) and type(getattr(b,"bot",b)).__name__=="PpoBot":
                    return dict(seed=seed,seat=seat,strict=strict,censored=True)
                raise
            if actual_branch is None and v.seat==seat and not v.phase.startswith("setup") and road is not None:
                virtual=replace(v,roads=v.roads[:road]+(None,)+v.roads[road+1:])
                actual_branch=branch(virtual,road,v.buildings,board_features(v.board))
            if v.seat==seat:
                if a.kind=="settlement":
                    x=a.args[0]
                    if anchor is None:anchor=x
                    elif second is None:second=x
                    if x in ports:
                        if first_port is None:first_port=v.turn
                        if v.phase=="main" and first_paid_port is None:first_paid_port=v.turn
                        if (v.phase=="main" and first_route_port is None and
                            x in network(g,seat,anchor) and x not in network(g,seat,second)):
                            first_route_port=v.turn
                        k=ports[x]
                        if (k is not None and v.phase=="main" and first_specialized is None and
                            x in network(g,seat,anchor) and x not in network(g,seat,second)):
                            first_specialized=v.turn
                            paired_supply=sum(6-abs(7-v.board.numbers[t]) for t in TOUCHES[second]
                                              if v.board.numbers[t] and v.board.resources[t]==k)
                if a.kind=="road" and v.phase=="setup_road" and road is None:
                    road=a.args[0]
                    _,target,d=options(v,road,False)
                if a.kind=="bank":
                    pay=a.args[0]
                    rate=bank_rate(v.board.ports,v.buildings,seat,pay)
                    if harbor_use is None and rate<4:harbor_use=v.turn
                    if rate==2 and first_specialized_use is None and any(
                            k==pay and g.buildings[x] and g.buildings[x][0]==seat and x in network(g,seat,anchor)
                            and x not in network(g,seat,second) for x,k in ports.items()):
                        first_specialized_use=v.turn
            sim.advance(a)
        if g.winner is None:return dict(seed=seed,seat=seat,strict=strict,censored=True)
        data[name]=dict(actual_branch=actual_branch,won=g.winner==seat,road=road,first=anchor,second=second,
                        distance=d,branch_edits=getattr(sim.bots[seat],'branch_edits',0),first_port=first_port,first_paid_port=first_paid_port,
                        first_route_port=first_route_port,harbor_use=harbor_use,first_specialized=first_specialized,
                        first_specialized_use=first_specialized_use,paired_supply=paired_supply)
    return dict(seed=seed,seat=seat,strict=strict,arms=data)

def summarize(rows):
    valid=[r["arms"] for r in rows if not r.get("censored")]
    return dict(games=len(valid),censored=len(rows)-len(valid),arms={
        k:dict(wins=sum(a[k]["won"] for a in valid),
               viable_first_branch=sum(bool(a[k]["actual_branch"]) for a in valid),
               average_branch_value=sum(a[k]["actual_branch"] or 0. for a in valid)/len(valid),
               first_settlement_changed=sum(a[k]["first"]!=a["incumbent"]["first"] for a in valid),
               branch_edits=sum(a[k]['branch_edits'] for a in valid),
               return_site_differs=sum(a[k]['second']!=a['matched']['second'] for a in valid),
               supported_ports=sum(a[k]['paired_supply'] is not None and a[k]['paired_supply']>=4 for a in valid),
               first_road_changed=sum(a[k]["road"]!=a["incumbent"]["road"] for a in valid),
               near_port=sum(a[k]["distance"] in (1,2) for a in valid),
               one_road_to_port=sum(a[k]["distance"]==1 for a in valid),
               **{f"{key}_through_turn_32":sum(a[k][key] is not None and a[k][key]<=32 for a in valid)
                   for key in ("first_port","first_paid_port","first_route_port","harbor_use","first_specialized","first_specialized_use")})
        for k in valid[0]})

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    report=json.loads(a.report.read_text())
    docs=Path("docs");index={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    live=(docs/index[CONTROL]["path"]).read_bytes()
    if sha256(live).hexdigest()!=PIN:raise ValueError("Wrong incumbent")
    champ=json.loads(live);graph=(docs/index["graph-imitation"]["path"]).read_bytes()
    cfg=report.get("candidate") or report["diagnostic_candidate"]
    label=next(k for k,v in report["profiles"].items() if cfg==v)
    arms={"incumbent":champ,"matched":report["profiles"]["matched"],label:cfg}
    with ProcessPoolExecutor(4,initializer=init,initargs=(str(docs/"runtime"),champ,graph)) as pool:
        rows=list(pool.map(partial(job,arms),((i,s) for i in range(BOARDS) for s in range(4)),chunksize=2))
    out=dict(seed=SEED,boards=BOARDS,selected=label,rows=rows,
             ordinary=summarize([r for r in rows if not r["strict"]]),
             strict=summarize([r for r in rows if r["strict"]]))
    assert all(q["first_settlement_changed"]==0 for k in ("ordinary","strict") for q in out[k]["arms"].values())
    print({k:out[k]["arms"] for k in ("ordinary","strict")})
    a.output.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")

if __name__=="__main__":main()
