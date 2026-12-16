"""Quantify how often true shared-roll terms affect anchored quote scores."""
from pathlib import Path as _RepoPath
import sys as _repo_sys
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[1]))
import training as _training
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from planning_joint_trade import choices
from run import Simulation
from train_joint_trade import init
import train_discard_horizon as core
import validate_strong as standard

def job(z):
    seed,i,p=z
    c=core._INCUMBENT
    s=Simulation(seed,core.seats_for(c,seed,p,standard.ORDERS[i%6]),resource_observers=True)
    counts=Counter();peak=0.;cases=[]
    for _ in range(20000):
        if s.game.winner is not None:break
        b,v=s.decision()
        locked=bool(getattr(b,"cert_queue",()) and b.cert_turn==v.turn and b.cert_queue[0] in v.actions)
        a=b.choose(v)
        if v.seat==p and a.kind=="counter":
            counts["counters"]+=1
            opts=choices(b,v,a,locked)
            if opts:
                counts["menus"]+=1
                _,(_,ind,joint),_,_=opts[0]
                xs=[(z.args,vol,ri,rj,(rj-ri)-(joint-ind),u,d) for z,(vol,ri,rj),u,d in opts[1:]]
                mag=max(abs(x[4]) for x in xs)
                counts["nonzero_interaction"]+=mag>1e-8
                counts["interaction_above_002"]+=mag>.002
                counts["interaction_above_01"]+=mag>.01
                peak=max(peak,mag)
                cases.append([v.turn,a.args,opts[0][1],xs])
        s.advance(a)
    assert s.game.winner is not None
    return dict(seed=seed,seat=p,order=i%6,counts=dict(counts),max_delta=peak,cases=cases)

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    r=json.loads(a.report.read_text());c=r["incumbent_config"]
    cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    g=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    with ProcessPoolExecutor(max_workers=7,initializer=init,initargs=(str(a.pages/"runtime"),c,g)) as pool:
        rows=list(pool.map(job,[(17823500+i,i,p) for i in range(18) for p in range(4)],chunksize=2))
    total=Counter()
    for r in rows:total.update(r["counts"])
    a.output.write_text(json.dumps(dict(counts=total,max_delta=max(r["max_delta"] for r in rows),rows=rows)))
if __name__=="__main__":main()
