"""Replay actual terms at matched counters and count confirmed transfers, not chosen quotes."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from fit_dense_value import CONTROL,PIN
from run import Simulation
from simulator import Offer
from survey_counter_execution import advance_negotiation
from survey_midgame_branches import snapshot
from train_revealed_counter import candidates,init
from train_discard_horizon import seats_for
import validate_strong as standard

BAND=25653400


def continuation(start,action,focal):
    s=snapshot(start)
    g=s.game; turn=g.turn; idx=len(g.events)
    q=Offer(focal,*action.args)
    values=advance_negotiation(s,action,q,focal)
    for _ in range(400):
        if g.winner is not None or g.turn>=turn+8:
            break
        bot,v=s.decision()
        try:
            nxt=bot.choose(v)
        except KeyError as e:
            if e.args==(19,) and type(bot).__name__=="PpoBot":
                return {**values,"followup_complete":False}
            raise
        s.advance(nxt)
    else:
        return {**values,"followup_complete":False}
    points=[0]*4
    for e in g.events[idx:]:
        if e.kind=="build" and e.data[1] in ("city","settlement") and any(e.data[-1]):
            points[e.data[0]]+=1
    return {**values,"followup_complete":True,"paid_points":points}


def job(entry):
    i,focal,config=entry
    seed=BAND+i
    s=Simulation(seed,seats_for(config,seed,focal,standard.ORDERS[i%6]),resource_observers=True)
    rng=Random(seed*4+focal)
    menus=edited=posterior_difference=0
    saved=None
    for _ in range(16000):
        if s.game.winner is not None:break
        bot,v=s.decision()
        if (v.seat==focal and v.offer is not None and v.phase=="main"
                and v.scores[focal]<8 and v.scores[v.offer.maker]<8):
            copy=deepcopy(bot)
        else:
            copy=None
        try:
            a=bot.choose(v)
        except KeyError as e:
            if e.args==(19,) and type(bot).__name__=="PpoBot":
                return dict(seed=seed,focal=focal,censored=True)
            raise
        if copy is not None and a.kind=="counter" and sum(a.args[1])==1 and sum(a.args[2]) in (2,3):
            menus+=1
            refs={"live":a}
            for k,cond in (("unconditioned",False),("conditioned",True)):
                shadow=deepcopy(copy)
                shadow.revealed_counter=(cond,1.8)
                b=shadow.choose(v)
                assert b.kind=="counter" and b.args[:2]==a.args[:2] and sum(b.args[2])==sum(a.args[2])
                s.game.validate(b)
                refs[k]=b
            if refs["conditioned"]!=refs["unconditioned"]:posterior_difference+=1
            if len(set(refs.values()))>1:
                edited+=1
                if rng.randrange(edited)==0:
                    saved=(snapshot(s),refs)
        s.advance(a)
    else:
        return dict(seed=seed,focal=focal,censored=True)
    result=dict(seed=seed,focal=focal,menus=menus,edited=edited,posterior_difference=posterior_difference)
    if saved:
        g,refs=saved
        shared={}
        outcomes={}
        for k,action in refs.items():
            if action not in shared:
                shared[action]=continuation(g,action,focal)
            outcomes[k]={"terms":action.args,**shared[action]}
        result["sample"]=outcomes
    return result


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    docs=Path("docs")
    index={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    live=(docs/index[CONTROL]["path"]).read_bytes()
    if sha256(live).hexdigest()!=PIN:raise ValueError("Wrong champion")
    champ=json.loads(live)
    cfg=candidates(champ)["weight-1.8-conditioned"]
    cfg["revealed_counter"]={"condition":False,"weight":0.}
    graph=(docs/index["graph-imitation"]["path"]).read_bytes()
    with ProcessPoolExecutor(7,initializer=init,initargs=(str(docs/"runtime"),champ,graph)) as pool:
        rows=list(pool.map(job,((i,p,cfg) for i in range(36) for p in range(4)),chunksize=2))
    n=Counter(); totals={}
    for row in rows:
        if row.get("censored"):
            n["censored"]+=1
            continue
        n["complete"]+=1
        for k in ("menus","edited","posterior_difference"):n[k]+=row[k]
        if "sample" not in row:continue
        n["sampled"]=n["sampled"]+1
        for k,z in row["sample"].items():
            t=totals.setdefault(k,Counter())
            t["accepted"]+=z["accepted"];t["closed"]+=z["closed"];t["net_cards"]+=z["net_cards"]
            t["followup_complete"]+=z["followup_complete"]
            if z["followup_complete"]:
                t["focal_paid_points"]+=z["paid_points"][row["focal"]]
                t["partner_paid_points"]+=z["paid_points"][z["terms"][0]]
    a.output.write_text(json.dumps({"seed":BAND,"boards":36,"weight":1.8,
        "counts":n,"totals":totals,"rows":rows},separators=(",",":"))+"\n")
    print(n,totals)


if __name__=="__main__":
    main()
