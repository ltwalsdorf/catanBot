"""Separate inability to pay from refusal in ordinary off-turn trade replies."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

from fit_dense_value import CONTROL,PIN
from hashlib import sha256
from planning_trade_defense import active_seat
from planning_trade_wait_risk import case,WEIGHTS,select
from run import Simulation
from simulator import Action
from train_planning_v2 import save
import train_discard_horizon as core
from train_trade_wait_risk import init
import validate_strong as standard

BANDS={"ordinary":(23655000,18,False),"conservative":(23656000,18,True)}

def run(job):
    i,seed,p,strict=job
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    g=sim.game
    rows=[]
    for _ in range(20000):
        if g.winner is not None:break
        bot,v=sim.decision()
        queued=v.seat==p and bool(bot.cert_queue)
        a=bot.choose(v)
        if v.seat==p and v.phase=="main" and v.offer is not None and active_seat(v)!=p and (
            Action("reject") in v.actions or Action("cancel") in v.actions):
            o=v.offer
            reply=Action("reject") in v.actions
            available=Action("accept" if reply else "confirm") in v.actions
            given,taken=(o.take,o.give) if p==o.target else (o.give,o.take)
            assert p in (o.maker,o.target)
            picked=a.kind in ("accept","confirm")
            assert available or not picked
            extra=case(bot,v,a,queued)
            rows.append(dict(turn=v.turn,reply=reply,available=available,net=sum(taken)-sum(given),
                cards=sum(v.hand),decision=a.kind,eligible=extra is not None,
                veto=[select(a,extra,"forecast",w)!=a for w in WEIGHTS],
                immediate_veto=[select(a,extra,"immediate",w)!=a for w in WEIGHTS]))
        sim.advance(a)
    else:raise RuntimeError("Descriptive audit did not finish")
    return {"seed":seed,"seat":p,"order":i%6,"won":int(g.winner==p),"observations":rows}

def summary(rows):
    c=Counter()
    for r in rows:
        for d in r["observations"]:
            k="reply" if d["reply"] else "confirm"
            c[k]+=1
            c[k+(":able" if d["available"] else ":unable")]+=1
            c[k+(":able" if d["available"] else ":unable")+":"+d["decision"]]+=1
            if d["net"]>0:
                j=k+":net_positive"
                c[j]+=1
                c[j+(":able" if d["available"] else ":unable")]+=1
                c[j+":"+d["decision"]]+=1
                c[j+":eligible"]+=d["eligible"]
                for i,w in enumerate(WEIGHTS):
                    c[j+f":forecast_veto:{w}"]+=d["veto"][i]
                    c[j+f":immediate_veto:{w}"]+=d["immediate_veto"][i]
    return dict(c)

def main():
    p=ArgumentParser(description=__doc__)
    for n in ("pages","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    model=a.pages/"models"/(CONTROL+".json")
    assert sha256(model.read_bytes()).hexdigest()==PIN
    cfg=json.loads(model.read_text())
    cat={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
                             initargs=(str(a.pages/"runtime"),cfg,graph)) as pool:
        r={}
        for n,(lo,b,s) in BANDS.items():
            rows=list(pool.map(run,[(i,lo+i,p,s) for i in range(b) for p in range(4)],chunksize=2))
            r[n]={"panel":BANDS[n],"summary":summary(rows),"rows":rows}
            print(n,r[n]["summary"],flush=True)
    save(a.out,r)

if __name__=="__main__":main()
