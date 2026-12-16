"""Measure exact anchor changes, same-state memory delta, and point completion."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import validate_strong as standard
from audit_port_bridge import summary
from planning_lap_intent import pick
from run import Simulation,simulate
from train_lap_intent import init
from train_discard_horizon import seats_for


def one(model,control,job):
    mode,i,seed,p=job
    strict=mode=="strict"
    lineup=standard.ORDERS[i%6] if mode!="mirror" else ("incumbent",)*3
    s=Simulation(seed,seats_for(model,seed,p,lineup,strict),resource_observers=True)
    g=s.game
    tall=Counter()
    changes=[]
    for _ in range(20000):
        if g.winner is not None:break
        b,v=s.decision()
        prior=getattr(b,"edited_turn",None)
        a=b.choose(v)
        if v.seat==p and (b.last_certificate or b.last_winning_quote):
            assert b.intent_info is None
            tall["unchanged_certificates_and_quotes"]+=1
        if v.seat==p and b.intent_info:
            old,new,target,current,saved=b.intent_info
            assert new==a
            tall.update(considered=1,retained=saved is not None,
                        differed_from_snapshot=saved is not None and saved!=current)
            if saved is not None and saved!=current and prior!=v.turn:
                memory=pick(b,v,old,saved)
                snapshot=pick(b,v,old,current)
                tall["same_state_memory_differences"]+=memory!=snapshot
            else:
                memory=snapshot=a
            if a!=old:
                assert a in v.actions
                g.validate(a)
                tall.update(edited=1,retained_edit=saved is not None and saved!=current)
                tall[old.kind+"->"+a.kind]+=1
                changes.append(dict(turn=g.turn,was=[old.kind,old.args],done=[a.kind,a.args],
                    target=[target.kind,target.args[0]],snapshot_choice=[snapshot.kind,snapshot.args],
                    memory_choice=[memory.kind,memory.args],built_same_turn=False,built_next_lap=False))
        start,stamp=len(g.events),g.turn
        s.advance(a)
        for e in g.events[start:]:
            if e.kind=="build" and e.data[0]==p and e.data[1] in ("city","settlement"):
                for x in changes:
                    if e.data[1:3]==tuple(x["target"]):
                        if stamp==x["turn"]:x["built_same_turn"]=True
                        if stamp==x["turn"]+4:x["built_next_lap"]=True
    assert g.winner is not None
    for row in changes:
        tall.update(target_this_turn=row["built_same_turn"],target_next_lap=row["built_next_lap"])
    c,_=simulate(seed,bots=seats_for(control,seed,p,lineup,strict),resource_observers=True)
    assert c.winner is not None
    return dict(seed=seed,focal=p,order=i%6,counts=dict(tall),changes=changes,
                games=[dict(won=int(m.winner==p),**summary(m,p)) for m in (c,g)])


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    r=json.loads(a.report.read_text());cfg=r["candidate"] or r["diagnostic_candidate"];ctrl=r["incumbent_config"]
    cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    out={}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),ctrl,graph)) as pool:
        for mode,start in (("mixed",17261000),("strict",17261500),("mirror",17262000)):
            rows=list(pool.map(partial(one,cfg,ctrl),[(mode,i,start+i,p) for i in range(24) for p in range(4)],chunksize=2))
            cov=Counter();c=Counter();stats=[Counter(),Counter()]
            for row in rows:
                c.update(row["counts"])
                if row["changes"]:cov[f'{row["focal"]}:{row["order"]}']+=len(row["changes"])
                for t,k in zip(stats,row["games"]):t.update(k)
            out[mode]=dict(rows=rows,counts=dict(c),games=list(map(dict,stats)),coverage=dict(cov))
            print(mode,out[mode]["counts"],out[mode]["games"],flush=True)
    a.output.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")

if __name__=="__main__":
    main()
