"""Measure how often the two fitted hazards choose differently on the same legal menu."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
import json
from pathlib import Path
from planning_robber_duration import read
from run import Simulation
import train_discard_horizon as core
from train_robber_duration import init
import validate_strong as standard

def probe(cand,other,job):
    seed,i,seat=job
    sim=Simulation(seed,core.seats_for(cand,seed,seat,standard.ORDERS[i%6]),resource_observers=True)
    g=sim.game; record=[]
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision()
        if v.phase=="robber" and v.seat==seat:
            alt=deepcopy(b)
            alt.duration=read(other["robber_duration"])
            y=alt.choose(v)
            a=b.choose(v)
            assert a in v.actions and y in v.actions
            if b.duration_info:
                assert alt.duration_info is not None
                anchor,x,d0,d1=b.duration_info
                same,z,c0,c1=alt.duration_info
                assert anchor==same and x==a and y==z
                record.append([v.turn,b.pre_roll,anchor.args,a.args,y.args,d0,d1,c0,c1])
            else:assert alt.duration_info is None
        else:a=b.choose(v)
        sim.advance(a)
    assert g.winner is not None
    return [seed,i%6,seat,record]

def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--pages",type=Path,required=True)
    ap.add_argument("--report",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    r=json.loads(args.report.read_bytes())
    cat={b["id"]:b for b in json.loads((args.pages/"bots.json").read_text())}
    graph=(args.pages/cat["graph-imitation"]["path"]).read_bytes()
    with ProcessPoolExecutor(max_workers=3,initializer=init,initargs=(
            str(args.pages/"runtime"),r["incumbent_config"],graph)) as pool:
        rows=list(pool.map(partial(probe,r["diagnostic_candidate"],r["configs"][r["matched_control"]]),
                           [(18408000+i,i,f) for i in range(12) for f in range(4)],chunksize=2))
    c=Counter();seat_orders=set()
    for seed,order,seat,trace in rows:
        for turn,pre,base,a,b,d0,d1,c0,c1 in trace:
            c.update(menus=1,pre_roll=int(pre),different=int(a!=b),different_tiles=int(a[0]!=b[0]),
                     candidate_changes=int(a!=base),control_changes=int(b!=base))
            if a!=b:seat_orders.add((seat,order))
    args.output.write_text(json.dumps(dict(summary=dict(c,different_cells=len(seat_orders)),rows=rows),indent=2)+"\n")

if __name__=="__main__":main()
