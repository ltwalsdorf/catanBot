"""Audit copayout_funding choices on independent boards."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

from fit_dense_value import CONTROL, PIN
from run import Simulation
import train_discard_horizon as core
from train_copayout_funding import init
import validate_strong as standard

SEED=30055500
BOARDS=48

def job(arms,spec):
    i,seat=spec
    seed=SEED+i
    strict=(i//6+seat)%2==1
    data={}
    for name,cfg in arms.items():
        sim=Simulation(seed,core.seats_for(cfg,seed,seat,standard.ORDERS[i%6],strict),resource_observers=True)
        g=sim.game
        research=roads=builds=changed=0
        for _ in range(20000):
            if g.winner is not None:break
            b,v=sim.decision()
            before=getattr(b,"copayout_edits",0)
            try:
                a=b.choose(v)
            except KeyError as e:
                if e.args==(19,) and type(getattr(b,"bot",b)).__name__=="PpoBot":
                    return dict(seed=seed,seat=seat,strict=strict,censored=True)
                raise
            if v.seat==seat:
                research+=a.kind=="buy"
                roads+=v.phase=="main" and a.kind=="road"
                builds+=v.phase=="main" and a.kind in ("settlement","city")
                changed+=getattr(b,"copayout_edits",0)-before
            sim.advance(a)
        if g.winner is None:return dict(seed=seed,seat=seat,strict=strict,censored=True)
        data[name]=dict(won=g.winner==seat,research=research,roads=roads,point_builds=builds,copayout_edits=changed)
    return dict(seed=seed,seat=seat,strict=strict,arms=data)


def summarize(rows):
    valid=[r["arms"] for r in rows if not r.get("censored")]
    return dict(games=len(valid),censored=len(rows)-len(valid),arms={
        k:{metric:sum(a[k][metric] for a in valid) for metric in
           ("won","research","roads","point_builds","copayout_edits")} for k in valid[0]})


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
    print({k:out[k]["arms"] for k in ("ordinary","strict")})
    a.output.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")

if __name__=="__main__":main()
