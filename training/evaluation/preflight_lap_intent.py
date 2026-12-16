"""Small independent pilot: collect actual changed moves before fitting."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from run import Simulation
from train_lap_intent import init,model
from train_discard_horizon import seats_for
import validate_strong as standard

def pilot(cfg,x):
    strict,i,p=x
    seed=17209000+500*strict+i
    sim=Simulation(seed,seats_for(cfg,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    c=Counter()
    for _ in range(20000):
        if sim.game.winner is not None:return [strict,i,p,dict(c)]
        bot,v=sim.decision()
        a=bot.choose(v)
        if v.seat==p and bot.intent_info:
            old,picked,target,current,saved=bot.intent_info
            c.update(examined=1,saved=saved is not None,cross_lap=saved is not None and saved!=current)
            if picked!=old:
                assert a in v.actions
                c.update(changed=1,memory_only=saved is not None and saved!=current)
                c[old.kind+"->"+picked.kind]+=1
        sim.advance(a)
    raise RuntimeError("Pilot game unfinished")

def main():
    p=ArgumentParser()
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    src=json.loads((a.pages/"models/planning-robust-evolution-70.json").read_text())
    cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    cfg=model(src,("persistent",2.7,.095))
    with ProcessPoolExecutor(max_workers=7,initializer=init,initargs=(str(a.pages/"runtime"),src,graph)) as pool:
        rows=list(pool.map(partial(pilot,cfg),[(mode,i,s) for mode in (False,True) for i in range(6) for s in range(4)],chunksize=2))
    stats={}
    for mode in (False,True):
        key="strict" if mode else "mixed"
        active=[r for r in rows if r[0]==mode]
        assert len({(x[1],x[2]) for x in active})==24
        c=Counter()
        for row in active:c.update(row[3])
        coverage=len([r for r in active if r[3].get("changed",0)])
        stats[key]=dict(counts=dict(c),edited_cells=coverage)
    ok=all(x["counts"].get("changed",0)>=12 and x["edited_cells"]>=6 for x in stats.values())
    a.output.write_text(json.dumps(dict(ok=ok,stats=stats,rows=rows),indent=2,sort_keys=True)+"\n")
    print(stats,ok,flush=True)
    if not ok:raise SystemExit(2)

if __name__=="__main__":
    main()
