"""Verify same-state menu changes, continuing activity, and confirmed trades."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import validate_strong as standard
from audit_port_bridge import summary
from planning_funded_breadth import comparison
from run import Simulation,simulate
from train_funded_breadth import init
from train_discard_horizon import seats_for


def one(model,control,job):
    mode,i,seed,p=job
    strict=mode=="strict"
    lineup=standard.ORDERS[i%6] if mode!="mirror" else ("incumbent",)*3
    s=Simulation(seed,seats_for(model,seed,p,lineup,strict),resource_observers=True)
    g=s.game;c=Counter();changes=[]
    for _ in range(20000):
        if g.winner is not None:break
        b,v=s.decision()
        a=b.choose(v)
        if v.seat==p and (b.last_certificate or b.last_winning_quote):
            assert b.breadth_info is None
            c["cert_or_winning_quote_unchanged"]+=1
        if v.seat==p and b.breadth_info:
            anchor,chosen,info=b.breadth_info
            c["focal_main"]+=1
            if info is not None:
                c["eligible_spend_menu"]+=1
                profile=b.breadth
                b.breadth=(("single" if profile[0]=="joint" else "joint"),*profile[1:])
                matched,_=comparison(b,v,anchor)
                b.breadth=profile
                assert matched in v.actions
                c["joint_single_choice_differences"]+=matched!=chosen
                if a!=anchor:
                    assert a==chosen and a.kind!="end" and a in v.actions
                    if anchor.kind in ("city","settlement"):assert a.kind in ("city","settlement")
                    g.validate(a)
                    c.update(edited=1)
                    c[anchor.kind+"->"+a.kind]+=1
                    changes.append(dict(turn=g.turn,anchor=[anchor.kind,anchor.args],selected=[a.kind,a.args],
                        matched=[matched.kind,matched.args],menu_count=info[0],advantage=info[1],
                        own_points_by_next_lap=0))
        start,stamp=len(g.events),g.turn
        s.advance(a)
        for e in g.events[start:]:
            if e.kind=="build" and e.data[0]==p and e.data[1] in ("city","settlement"):
                for row in changes:
                    if stamp in (row["turn"],row["turn"]+4):
                        row["own_points_by_next_lap"]+=1
    assert g.winner is not None
    old,_=simulate(seed,bots=seats_for(control,seed,p,lineup,strict),resource_observers=True)
    assert old.winner is not None
    for x in changes:
        c["descriptive_two_point_followthrough"]+=x["own_points_by_next_lap"]>=2
    return dict(seed=seed,focal=p,order=i%6,counts=dict(c),changes=changes,
                games=[dict(won=int(x.winner==p),**summary(x,p)) for x in (old,g)])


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
        for mode,start in (("mixed",17361000),("strict",17361500),("mirror",17362000)):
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
