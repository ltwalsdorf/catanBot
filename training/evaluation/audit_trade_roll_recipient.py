"""Distinguish exact completed targeted offers from accept/counter/retarget."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip,json
from hashlib import sha256
from pathlib import Path

from fit_dense_value import CONTROL,PIN
from planning_fair_build import funds,position
from train_planning_v2 import save
from train_trade_roll_recipient import init,ARCH,BAND
from run import Simulation
import train_discard_horizon as core
import validate_strong as standard

SEED=BAND+9000
BOARDS=18


class Receipt:
    def __init__(self):
        self.pending=None
        self.rows=[]

    def open(self,g,a,p,route):
        if a.kind!="offer" or g.active!=p or a.args[0] is None:return
        target,give,take=a.args
        assert self.pending is None
        row=dict(turn=g.turn,target=target,give=give,take=take,edited=bool(route and route[0]!=route[1]),
                 reply=None,terminal=None)
        self.rows.append(row);self.pending=row

    def advance(self,g,p,a):
        row=self.pending
        target=row["target"] if row else -1
        last=len(g.events)
        original=g.offer
        hand=tuple(g.players[target].cards) if row else None
        own=tuple(g.players[p].cards) if row else None
        return last,original,target,hand,own

    def after(self,g,p,a,before):
        if self.pending is None:return
        row=self.pending
        start,o,target,hand,own=before
        for e in g.events[start:]:
            if e.kind=="offer":
                q=e.data[0]
                assert q.maker==p and (q.target,q.give,q.take)==(row["target"],row["give"],row["take"])
            elif e.kind=="accept":
                row["reply"]="accept"
            elif e.kind in ("counter","reject","cancel"):
                row["terminal"]=e.kind;self.pending=None
            elif e.kind=="trade":
                q=e.data[0]
                assert q==o and q.maker==p and q.target==target and row["reply"]=="accept"
                row["terminal"]="confirmed";self.pending=None
                for seat,stock,name in ((target,hand,"recipient"),(p,own,"focal")):
                    ks=position(tuple(g.buildings),tuple(g.roads),seat)
                    row["new_"+name]=sorted(funds(tuple(g.players[seat].cards),ks)-funds(stock,ks))

    def tag_build(self,g):
        timeline=[];t=0
        for e in g.events:
            if e.kind=="turn":t+=1
            if e.kind=="build" and e.data[1] in ("city","settlement") and any(e.data[3]):
                timeline.append((t,e.data[0],e.data[1]))
        for row in self.rows:
            if row["terminal"]=="confirmed":
                own=row["turn"]
                tgt=own+(row["target"]-own)%4
                row["recipient_paid"]=[k for t,s,k in timeline if t==tgt and s==row["target"]]
                row["focal_paid"]=[k for t,s,k in timeline if t==own and s==own%4]


def run(job):
    i,p,strict,mode=job
    seed=SEED+i
    c=core._INCUMBENT
    if mode!="live":
        c={**c,"architecture":ARCH,"recipient_roll":dict(mode=2 if mode=="forecast" else 1,floor=.06)}
    sim=Simulation(seed,core.seats_for(c,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    g=sim.game;b0=Receipt()
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision()
        try:a=b.choose(v)
        except KeyError as e:
            if e.args==(19,) and type(getattr(b,"bot",b)).__name__=="PpoBot":
                return dict(seed=seed,seat=p,censored=True,rows=[])
            raise
        if v.seat==p:b0.open(g,a,p,getattr(b,"route_info",None))
        before=b0.advance(g,p,a)
        sim.advance(a)
        b0.after(g,p,a,before)
    else:raise RuntimeError("unfinished diagnostics")
    b0.tag_build(g)
    return dict(seed=seed,seat=p,winner=g.winner,rows=b0.rows)


def summary(v):
    s=Counter()
    for r in v:
        if r.get("censored"):
            s["censored"]+=1
            continue
        s["wins"]+=r["winner"]==r["seat"]
        for q in r["rows"]:
            assert q["terminal"]
            s["issued"]+=1;s["edited"]+=q["edited"]
            s[q["terminal"]]+=1
            if q["terminal"]=="confirmed":
                for stat in ("new_recipient","new_focal","recipient_paid","focal_paid"):
                    s[stat]+=bool(q[stat])
                s["edited_confirmed"]+=q["edited"]
    return s


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("pages","raw","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    main=a.pages/"models"/(CONTROL+".json")
    assert sha256(main.read_bytes()).hexdigest()==PIN
    c=json.loads(main.read_text())
    cat={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    raw={}
    with ProcessPoolExecutor(max_workers=7,initializer=init,initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        for k,b in (("ordinary",False),("conservative",True)):
            raw[k]={m:list(pool.map(run,((i,p,b,m) for i in range(BOARDS) for p in range(4)),chunksize=2))
                for m in ("live","static","forecast")}
            print(k,{m:summary(v) for m,v in raw[k].items()},flush=True)
    with a.raw.open("wb") as f,gzip.GzipFile(fileobj=f,mode="wb",mtime=0,filename="") as z:
        z.write((json.dumps(raw,sort_keys=True,separators=(",",":"))+"\n").encode())
    save(a.output,dict(experiment="226-receipts",diagnostic_only=True,seed=SEED,boards=BOARDS,
        incumbent=CONTROL,incumbent_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),
        design="Fresh natural full games in the same two markets, exact original terms and beneficiary tracked. A counter is a new deal and intentionally not credited. Followup paid builds are descriptive, not a causal consequence of the deal.",
        results={k:{m:summary(v) for m,v in a.items()} for k,a in raw.items()},
        raw=dict(path=str(a.raw),sha256=sha256(a.raw.read_bytes()).hexdigest())))
if __name__=="__main__":main()
