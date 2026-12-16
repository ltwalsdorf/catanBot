"""Observe actual early paid roads and third settlements after staged drafts."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

from run import Simulation
from train_opening_sequence import init
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard

PANELS={"ordinary":(24011000,12,False),"conservative":(24012000,12,True)}

def play(arms,job):
    i,seed,p,strict=job
    records={}
    for name,cfg in arms:
        sim=Simulation(seed,core.seats_for(cfg,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
        g=sim.game
        draft=None
        paid_road=None
        paid_settlement=None
        for _ in range(20000):
            if g.winner is not None:break
            bot,v=sim.decision()
            a=bot.choose(v)
            if v.seat==p and v.phase=="setup_settlement" and sum(bool(x and x[0]==p) for x in v.buildings)==1:
                draft=a.args[0]
            n=len(g.events)
            sim.advance(a)
            for e in g.events[n:]:
                if e.kind!="build" or e.data[0]!=p or not any(e.data[3]):continue
                if e.data[1]=="road" and paid_road is None:paid_road=(v.turn,n)
                if e.data[1]=="settlement" and paid_settlement is None:paid_settlement=(v.turn,n)
        else:raise RuntimeError("Unfinished opening sequence audit")
        records[name]=dict(second=draft,first_paid_road=paid_road,first_paid_settlement=paid_settlement,games=1,
            road_by_4=int(paid_road is not None and paid_road[0]<4),
            settlement_by_8=int(paid_settlement is not None and paid_settlement[0]<8),
            road_settlement_sequence_by_8=int(paid_road is not None and paid_settlement is not None
                and paid_road[0]<4 and paid_road<paid_settlement and paid_settlement[0]<8),
            settlement_by_16=int(paid_settlement is not None and paid_settlement[0]<16),
            win=int(g.winner==p))
    return [seed,p,records]

def main():
    p=ArgumentParser(description=__doc__)
    for s in ("pages","report","output"):p.add_argument("--"+s,type=Path,required=True)
    p.add_argument("--workers",type=int,default=7);a=p.parse_args()
    r=json.loads(a.report.read_text());cfg=r["incumbent_config"]
    graph=(a.pages/next(x["path"] for x in json.loads((a.pages/"bots.json").read_text()) if x["id"]=="graph-imitation")).read_bytes()
    arms=(("joint",r["diagnostic_candidate"]),("independent",r["independent_control"]),("incumbent",cfg))
    out={}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),cfg,graph)) as pool:
        for k,(seed,n,strict) in PANELS.items():
            rows=list(pool.map(partial(play,arms),[(i,seed+i,p,strict) for i in range(n) for p in range(4)],chunksize=2))
            totals={name:Counter() for name,_ in arms}
            drafts=Counter()
            for _,_,one in rows:
                for name,d in one.items():
                    totals[name].update({k:v for k,v in d.items() if k in
                        ("games","road_by_4","settlement_by_8","road_settlement_sequence_by_8","settlement_by_16","win")})
                    drafts[name]+=d["second"]!=one["incumbent"]["second"]
            out[k]=dict(rows=rows,totals=totals,changed_second_drafts=drafts)
            print(k,totals,drafts,flush=True)
    save(a.output,out)
if __name__=="__main__":main()
