"""Use matched source positions and committed events to check rescue mechanics."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
import json
from pathlib import Path
import validate_strong as standard
from audit_port_bridge import summary
from diagnose_dice_variance import dice
from planning_trade_rescue import ACCEPT,CONFIRM,REJECT,CANCEL,sites,grants,payer_bundles,active_seat,change
from run import Simulation,simulate
from simulator import COSTS,covers
from train_trade_rescue import init
from train_discard_horizon import seats_for


def follow(sim,action,focal,tape):
    memo={}
    for bot in sim.bots:
        m=getattr(getattr(bot,"bot",bot),"model",None)
        if m is not None:memo[id(m)]=m
    s=deepcopy(sim,memo)
    s.bots[focal].rescue_off=True
    g=s.game
    g.dice=dice(tape)
    s.advance(action)
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==focal),g.score(focal,True)]
        b,v=s.decision();s.advance(b.choose(v))
    raise RuntimeError("Unfinished diagnostic fork")


def funnel(v,anchor,b):
    """Count all plausible structural stems before the learned risk/price filters."""
    if anchor not in (REJECT,CANCEL):
        return ()
    active=active_seat(v)
    p=v.seat
    offset=(p-active)%4
    action=ACCEPT if anchor==REJECT else CONFIRM
    if action not in v.actions:
        return ("reject_no_paying_action",)
    prefix=["rejected_payable"]
    if v.turn<8 or max(v.scores)>=9:
        return prefix
    scope,_,_,positive=b.rescue
    if anchor==REJECT and (scope=="confirm" or not 1<=offset<=(1 if scope=="next" else 2)):
        return prefix
    if anchor==CANCEL and offset!=0:
        return prefix
    prefix.append("point_timing_allowed")
    q,give,take=payer_bundles(v.offer,p)
    if sum(take)-sum(give)<int(positive) or v.scores[q]>=8 or not covers(v.hand,give):
        return prefix
    prefix.append("nonloss_safe_score_and_payment")
    goals=tuple({m.kind for m in sites(v,p)})
    if not goals or any(covers(v.hand,COSTS[k]) for k in goals):
        return prefix
    prefix.append("new_point_needed")
    if grants(v.hand,change(v.hand,give,take),goals):
        prefix.append("covers_new_point")
    return prefix


def audited(model,control,job):
    mode,i,seed,p=job
    strict=mode=="strict"
    lineup=standard.ORDERS[i%6] if mode!="mirror" else ("incumbent",)*3
    s=Simulation(seed,seats_for(model,seed,p,lineup,strict),resource_observers=True)
    g=s.game
    changes=[]
    tall=Counter()
    for _ in range(20000):
        if g.winner is not None:break
        b,v=s.decision()
        a=b.choose(v)
        if v.seat==p and v.offer is not None:
            tall["domestic_response"]+=1
            tall["rejected_or_cancelled"]+=a in (REJECT,CANCEL)
            tall.update(funnel(v,b.last_rescue[0] if b.last_rescue else a,b))
        if v.seat==p and b.last_rescue:
            anchor,new,target,delay,risk,value,profit=b.last_rescue
            assert a==new and anchor in (REJECT,CANCEL)
            shadow=deepcopy(g)
            shadow.validate(a);shadow.step(a);shadow.check_invariants()
            if a==ACCEPT:
                assert CONFIRM in shadow.legal_actions()
                shadow.step(CONFIRM);shadow.check_invariants()
            w=shadow.view(seat=p)
            assert target in sites(w,p) and covers(w.hand,COSTS[target.kind])
            if delay==0:
                shadow.validate(target);shadow.step(target);shadow.check_invariants()
            d=dict(turn=g.turn,delay=delay,goal=[target.kind,target.args[0]],risk=risk,
                   value=value,profit=profit,source_action=anchor.kind,new_action=a.kind,confirmed=False,
                   built_kind=False,built_site=False)
            if not changes:
                tape=(seed*4+p)^0x31B7E53
                d["single_switch"]=[follow(s,k,p,tape) for k in (anchor,a)]
            changes.append((v.offer,d))
        stamp,start=g.turn,len(g.events)
        s.advance(a)
        for e in g.events[start:]:
            for offer,d in changes:
                if not d["confirmed"] and stamp==d["turn"] and e.kind=="trade" and e.data[0]==offer:
                    d["confirmed"]=True
                if d["confirmed"] and stamp==d["turn"]+d["delay"] and e.kind=="build" and e.data[:2]==(p,d["goal"][0]):
                    d["built_kind"]=True
                    d["built_site"]|=e.data[2]==d["goal"][1]
    assert g.winner is not None
    c,_=simulate(seed,bots=seats_for(control,seed,p,lineup,strict),resource_observers=True)
    assert c.winner is not None
    rows=[d for _,d in changes]
    for d in rows:
        tall.update(rescues=1,executed=d["confirmed"],same_turn_confirm=d["confirmed"] and not d["delay"],
                    realized_kind=d["built_kind"],realized_site=d["built_site"],
                    positive_rescues=d["confirmed"] and d["profit"]>0)
    return dict(seed=seed,focal=p,order=i%6,mode=mode,counts=dict(tall),changes=rows,
                games=[dict(won=int(m.winner==p),**summary(m,p)) for m in (c,g)])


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
    roster={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    out={}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),ctrl,graph)) as pool:
        for mode,base in (("mixed",17161000),("strict",17161500),("mirror",17162000)):
            jobs=[(mode,i,base+i,p) for i in range(24) for p in range(4)]
            rows=list(pool.map(partial(audited,cfg,ctrl),jobs,chunksize=2))
            counts=Counter();stats=[Counter(),Counter()];coverage=Counter()
            for row in rows:
                counts.update(row["counts"])
                for t,v in zip(stats,row["games"]):t.update(v)
                if row["changes"]:coverage[f'{row["focal"]}:{row["order"]}']+=len(row["changes"])
            out[mode]=dict(rows=rows,counts=dict(counts),coverage=dict(coverage),games=list(map(dict,stats)))
            print(mode,out[mode]["counts"],out[mode]["games"],flush=True)
    a.output.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")

if __name__=="__main__":
    main()
