"""Compare two public pace estimates on the same legal choice and history."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from copy import deepcopy
import json
from pathlib import Path
from planning_pace_response import KINDS,read
from run import Simulation
import train_discard_horizon as core
from train_pace_response import init
import validate_strong as standard

def job(cand,control,z):
    seed,i,p=z
    sim=Simulation(seed,core.seats_for(cand,seed,p,standard.ORDERS[i%6]),resource_observers=True)
    g=sim.game;results=[]
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision()
        if v.seat==p and v.phase=="main" and v.offer is None and max(v.scores)<9 and len(
                {a.kind for a in v.actions}&set(KINDS))>1:
            shadow=deepcopy(b)
            shadow.pace=read(control["pace_response"])
            a=b.choose(v);alt=shadow.choose(v)
            first,second=b.pace_info,shadow.pace_info
            assert (first is None)==(second is None)
            if first:
                assert first[0]==second[0]
                results.append([v.turn,first[0].kind,a.kind,alt.kind,first[2],second[2]])
        else:a=b.choose(v)
        sim.advance(a)
    assert g.winner is not None
    return [seed,i%6,p,results]

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    r=json.loads(a.report.read_bytes())
    cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    with ProcessPoolExecutor(max_workers=3,initializer=init,
                             initargs=(str(a.pages/"runtime"),r["incumbent_config"],graph)) as pool:
        rs=list(pool.map(partial(job,r["diagnostic_candidate"],r["coarse_control"]),
             [(18908000+i,i,p) for i in range(12) for p in range(4)],chunksize=2))
    count=Counter();cells=set()
    for _,order,p,rows in rs:
        for _,anchor,full,coarse,x,y in rows:
            count.update(menus=1,full_edits=int(full!=anchor),coarse_edits=int(coarse!=anchor),
                         different=int(full!=coarse),material_pressure_difference=int(abs(x-y)>.1))
            if full!=coarse:cells.add((p,order))
    a.output.write_text(json.dumps(dict(summary=dict(count,cells=len(cells)),rows=rs),indent=2)+"\n")
if __name__=="__main__":main()
