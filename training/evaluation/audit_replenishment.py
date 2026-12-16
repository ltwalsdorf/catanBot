"""Measure actual confirmed deals and exact same-state changes, not quote profits."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
import json
from pathlib import Path

from run import Simulation, simulate
from simulator import Action
from audit_port_bridge import summary
from train_replenishment import init
from train_discard_horizon import seats_for
import validate_strong as standard


def terms(g,p):
    counts=Counter()
    for e in g.events:
        if e.kind!="trade":
            continue
        o=e.data[0]
        if p not in (o.maker,o.target):
            continue
        own=o.maker==p
        peer=o.target if own else o.maker
        net=(sum(o.take)-sum(o.give))*(1 if own else -1)
        counts[f"{peer}:confirmed"]+=1
        counts[f"{peer}:positive"]+=net>0
        counts[f"{peer}:net"]+=net
    return dict(counts)


def one(model,control,job):
    mode,idx,seed,focal=job
    strict=mode=="strict"
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[idx%6]
    sim=Simulation(seed,seats_for(model,seed,focal,lineup,strict),resource_observers=True)
    g=sim.game
    count=Counter()
    changes=[]
    for j in range(20000):
        if g.winner is not None:
            break
        bot,v=sim.decision()
        check=v.seat==focal and v.phase=="main" and (v.offer is not None or Action("offer") in v.actions)
        lock=None
        if v.seat==focal and bot.cert_queue and bot.cert_turn==v.turn and bot.cert_queue[0] in v.actions:
            lock=bot.cert_queue[0]
        if check:
            old=deepcopy(bot)
            old.replenish_off=True
            anchor=old.choose(v)
            count["same_state"]+=1
        a=bot.choose(v)
        if lock is not None:
            assert a==lock
        if check and (bot.last_certificate or old.last_certificate ):
            assert a==anchor
            count["unaltered_certificates"]+=1
        if check and (bot.last_winning_quote or old.last_winning_quote):
            count["winning_quote_same" if a==anchor else "winning_quote_changed"]+=1
        if check and a!=anchor:
            g.validate(a)
            count[anchor.kind+"->"+a.kind]+=1
            if a.kind==anchor.kind and a.args!=anchor.args:
                count["changed_arguments"]+=1
            count["changes"]+=1
            changes.append([g.turn,[anchor.kind,anchor.args],[a.kind,a.args],bool(v.offer),len(bot.replenish_rows)])
        sim.advance(a)
    assert g.winner is not None
    old,_=simulate(seed,bots=seats_for(control,seed,focal,lineup,strict),resource_observers=True)
    assert old.winner is not None
    return dict(seed=seed,focal=focal,order=idx%6,mode=mode,changes=changes,counts=dict(count),
                games=[dict(won=int(x.winner==focal),**summary(x,focal),by_seat=terms(x,focal)) for x in (old,g)])


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    cfg=r["candidate"] or r["diagnostic_candidate"]
    ctrl=r["incumbent_config"]
    cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    buf=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    result={}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),ctrl,buf)) as pool:
        for m,start in (("mixed",17061000),("strict",17061500),("mirror",17062000)):
            jobs=[(m,i,start+i,s) for i in range(24) for s in range(4)]
            rows=list(pool.map(partial(one,cfg,ctrl),jobs,chunksize=2))
            count=Counter(); coverage=Counter(); totals=[Counter(),Counter()]
            for row in rows:
                count.update(row["counts"])
                if row["changes"]:
                    coverage[f'{row["focal"]}:{row["order"]}']+=1
                for tally,x in zip(totals,row["games"]):
                    tally.update({k:n for k,n in x.items() if k!="by_seat"})
            result[m]=dict(counts=dict(count),coverage=dict(coverage),games=list(map(dict,totals)),rows=rows)
            print(m,result[m]["counts"],result[m]["games"],flush=True)
    a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    main()
