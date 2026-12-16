"""Explain which fixed pilot positions offered real rival-edge preemption."""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import train_discard_horizon as core
from planning_award_block import lengths,menu,placed,policy_metrics
from run import Simulation
from train_award_block import init,PILOT_START,PILOT_BOARDS
import validate_strong as standard


def audit(job):
    i,p=job
    seed=PILOT_START+i
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,p,standard.ORDERS[i%6],bool(i%2)),
                   resource_observers=True)
    g=sim.game;c=Counter()
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision()
        lock=bool(getattr(b,"cert_queue",()))
        a=b.choose(v)
        if v.seat==p and a.kind in ("road","end"):
            c["anchor"]+=1
            legal=[q for q in v.actions if q.kind=="road" and q!=a]
            if (v.phase=="main" and not v.offer and not lock and not b.last_certificate
                and not b.last_winning_quote and v.turn>=12 and v.scores[p]<9 and legal):
                c["paid_alternative"]+=1
                old=lengths(v.buildings,v.roads)
                if old[p]>=2 and max(x for j,x in enumerate(old) if j!=p)>=2:
                    c["trail_filter"]+=1
                    ref=b.score(v,a,old)
                    if ref<100:
                        viable=[q for q in legal if ref-2.8<=b.score(v,q,old)<100]
                        if viable:
                            c["near_baseline_menu"]+=1
                            rr=v.roads if a.kind=="end" else placed(v.roads,p,a.args[0])
                            base=policy_metrics(v,rr,False)-policy_metrics(v,rr,True)
                            if any(policy_metrics(v,(r:=placed(v.roads,p,q.args[0])),False)
                                   -policy_metrics(v,r,True)>base+1e-8 for q in viable):
                                c["greater_preemption"]+=1
                            for mode in ("block","growth"):
                                if menu(b,v,a,lock,mode):c[mode+"_positive_menu"]+=1
        sim.advance(a)
    assert g.winner is not None
    return [seed,p,dict(c)]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pages",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    o=p.parse_args()
    c=json.loads((o.pages/"models/planning-robust-evolution-70.json").read_text())
    cat={x["id"]:x for x in json.loads((o.pages/"bots.json").read_text())}
    graph=(o.pages/cat["graph-imitation"]["path"]).read_bytes()
    with ProcessPoolExecutor(max_workers=7,initializer=init,initargs=(str(o.pages/"runtime"),c,graph)) as pool:
        rows=list(pool.map(audit,[(i,f) for i in range(PILOT_BOARDS) for f in range(4)],chunksize=2))
    total=Counter()
    for _,_,x in rows:total.update(x)
    o.output.write_text(json.dumps(dict(totals=dict(total),rows=rows),indent=2)+"\n")
    print(dict(total))


if __name__=="__main__":main()
