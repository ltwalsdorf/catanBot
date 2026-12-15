"""Descriptively check that personalized and pooled changes reach real transfer."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

from audit_premium_receipts import Census,step,summarize
from run import Simulation
from simulator import Offer
from train_counter_flex import init
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard

PANELS={"ordinary":(23911000,12,False),"conservative":(23912000,12,True)}

def play(arms,job):
    i,seed,p,strict=job
    results={}
    for name,cfg in arms:
        sim=Simulation(seed,core.seats_for(cfg,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
        g=sim.game;c=Census(p);edits=[];pending=None
        for _ in range(20000):
            if g.winner is not None:break
            bot,v=sim.decision();a=bot.choose(v)
            if v.seat==p and getattr(bot,"flex_info",None):
                prev,revised=bot.flex_info
                assert prev.kind=="counter" and revised==a and prev.args[:2]==revised.args[:2]
                if prev!=revised:
                    assert not (pending or bot.last_certificate or bot.last_winning_quote)
                    pending=dict(turn=v.turn,quote=Offer(p,*a.args),before=prev.args,
                        target=a.args[0],accepted=False,terminal=None)
            n=len(g.events);step(sim,c,a,v)
            if pending:
                for e in g.events[n:]:
                    if e.kind=="accept" and g.offer==pending["quote"]:
                        pending["accepted"]=True
                    elif e.kind in ("reject","cancel","counter","trade") and                         (e.kind!="counter" or e.data[0]!=pending["quote"]):
                        if e.kind=="trade":assert e.data[0]==pending["quote"]
                        pending["terminal"]="confirmed" if e.kind=="trade" else e.kind
                        edits.append(pending);pending=None;break
        else:raise RuntimeError("Unfinished supplemental audit")
        assert pending is None
        results[name]={"seed":seed,"seat":p,"order":i%6,"winner":g.winner,**c.complete(),
            "edits":[{**e,"quote":[e["quote"].maker,e["quote"].target,e["quote"].give,e["quote"].take]} for e in edits]}
    return results

def main():
    p=ArgumentParser(description=__doc__)
    for s in ("pages","report","output"):p.add_argument("--"+s,type=Path,required=True)
    p.add_argument("--workers",type=int,default=7);a=p.parse_args()
    r=json.loads(a.report.read_text());cfg=r["incumbent_config"]
    graph=(a.pages/next(x["path"] for x in json.loads((a.pages/"bots.json").read_text()) if x["id"]=="graph-imitation")).read_bytes()
    arms=(("seat",r["diagnostic_candidate"]),("pooled",r["pooled_control"]),("incumbent",cfg))
    out={}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),cfg,graph)) as pool:
        for n,(seed,num,strict) in PANELS.items():
            jobs=[(i,seed+i,f,strict) for i in range(num) for f in range(4)]
            rows=list(pool.map(partial(play,arms),jobs,chunksize=2))
            stats={}
            for k,_ in arms:
                one=[d[k] for d in rows]
                d=summarize(one)
                d.update(wins=sum(x["winner"]==x["seat"] for x in one),
                    edited_outcomes=Counter(z["terminal"] for x in one for z in x["edits"]))
                stats[k]=d
            out[n]=dict(panel=PANELS[n],results=stats,games=rows)
            print(n,{k:(v["wins"],v["gross"],v["edited_outcomes"]) for k,v in stats.items()},flush=True)
    save(a.output,out)
if __name__=="__main__":main()
