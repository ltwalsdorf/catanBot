"""Replay exact eligible quote decisions under both heads using identical public histories."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
import json
from pathlib import Path
from planning_trade_memory import read
from run import Simulation
from simulator import Action
from train_trade_memory import init
import train_discard_horizon as core
import validate_strong as standard

def compare(cand,other,job):
    s,i,p=job
    sim=Simulation(s,core.seats_for(cand,s,p,standard.ORDERS[i%6]),resource_observers=True)
    g=sim.game;rows=[]
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision()
        if (v.seat==p and v.offer is None and v.phase=="main" and v.scores[p]<8
                and b.quotes.turn>0 and Action("offer") in v.actions and b.last_offer!=v.turn):
            alt=deepcopy(b)
            alt.memory=read(other["trade_memory"])
            a=b.choose(v);q=alt.choose(v)
            ai=b.memory_info;qi=alt.memory_info
            if ai or qi:
                assert not b.last_certificate and not b.last_winning_quote
                assert not alt.last_certificate and not alt.last_winning_quote
                if ai and qi: assert ai[0]==qi[0]
                rows.append([v.turn,[a.kind,a.args],[q.kind,q.args],a!=q])
        else:a=b.choose(v)
        sim.advance(a)
    assert g.winner is not None
    return [s,i%6,p,rows]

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
        rs=list(pool.map(partial(compare,r["diagnostic_candidate"],r["price_control"]),
                         [(18608000+i,i,f) for i in range(12) for f in range(4)],chunksize=2))
    c=Counter();cells=set()
    for _,o,seat,rows in rs:
        for turn,x,y,edit in rows:
            c.update(compared=1,different=int(edit),both_offers=int(x[0]==y[0]=="offer"),
                     different_offers=int(edit and x[0]==y[0]=="offer"))
            if edit:cells.add((o,seat))
    a.output.write_text(json.dumps(dict(summary=dict(c,cells=len(cells)),rows=rs),indent=2)+"\n")
if __name__=="__main__":main()
