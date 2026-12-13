"""Fixed-seed 2x2 ablation of the released premium scorer's two callers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import subprocess

from planning_cards import read_cards
from planning_counteroffer import read_counter
from planning_monopoly import MonopolyBot,read_monopoly
from planning_snake import read_snake
from planning_trade_premium import PremiumBot,read_premium
from planning_v2 import parameters
from run import simulate
from train_planning_v2 import paired,save,scores
from train_trade_adaptive import init as initialize, seats_for
from validate_strong import ORDERS

FACTORS={"both-off":(False,False),"counters-only":(True,False),
         "openings-only":(False,True),"both-on":(True,True)}
CONFIG=None


class AblationBot(PremiumBot):
    def __init__(self,seed,seat,config,*,counters,openings):
        super().__init__(seed,seat,parameters(config["parameters"]),read_snake(config["snake"]),
            read_cards(config["cards"]),read_counter(config["counteroffer"]),read_monopoly(config["monopoly"]),
            read_premium(config["trade_premium"]))
        self.premium_counters=counters
        self.premium_openings=openings

    def choose(self,view):
        chooser=PremiumBot.choose if self.premium_counters else MonopolyBot.choose
        return chooser(self,view)

    def offers(self,view):
        generator=PremiumBot.offers if self.premium_openings else MonopolyBot.offers
        yield from generator(self,view)


def init(runtime,config,graph):
    global CONFIG
    CONFIG=config
    initialize(runtime,config,graph)


def game_stats(events, focal):
    offer=None
    kind=None
    attempts={"offer":0,"counter":0}
    closes=dict(attempts)
    for e in events:
        if e.kind in attempts:
            offer=e.data[0]
            kind=e.kind if offer.maker==focal and sum(offer.give)==1 and sum(offer.take) in (2,3) else None
            if kind: attempts[kind]+=1
        elif e.kind=="trade":
            if kind and e.data[0]==offer:
                closes[kind]+=1
            kind=None
        elif e.kind in ("turn","cancel"):
            kind=None
    return [attempts["offer"],attempts["counter"],closes["offer"],closes["counter"]]


def play(job):
    panel,variant,seed,order=job
    c,o=FACTORS[variant]
    wins=unfinished=vp=0
    totals=[0]*4
    for focal in range(4):
        bots=seats_for(CONFIG,seed,focal,ORDERS[order],panel=="conservative")
        bots[focal]=AblationBot(seed*4+focal,focal,CONFIG,counters=c,openings=o)
        game,_=simulate(seed,bots=bots,resource_observers=True)
        wins+=int(game.winner==focal)
        unfinished+=int(game.winner is None)
        vp+=game.score(focal,True)
        for i,n in enumerate(game_stats(game.events,focal)):totals[i]+=n
    return panel,variant,[seed,wins,4,unfinished,vp,*totals]


def panel_report(rows):
    x={k:[v[:5] for v in vals] for k,vals in rows.items()}
    contrasts={f"{a} minus {b}":paired(x[a],x[b]) for a,b in (
        ("both-on","both-off"),("counters-only","both-off"),("openings-only","both-off"),
        ("both-on","counters-only"),("both-on","openings-only"))}
    difference=[]
    for on,off,c,o in zip(x["both-on"],x["both-off"],x["counters-only"],x["openings-only"]):
        assert on[0]==off[0]==c[0]==o[0]
        difference.append((on[1]+off[1]-c[1]-o[1])/4)
    from train_planning_v2 import ci
    contrasts["interaction: both-on + both-off minus single-feature variants"]={"gain":sum(difference)/len(difference),"ci95":ci(difference)}
    return {"models":{k:scores(v) for k,v in x.items()},"paired_contrasts":contrasts,
            "trades":{k:dict(zip(("premium_offered","premium_countered","offer_completed","counter_completed"),
                           (sum(row[i] for row in vals) for i in range(5,9)))) for k,vals in rows.items()}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    boards=144
    seeds={"champion-mixed":5211100,"conservative":5217100}
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    ident="planning-trade-premium-31"
    config=json.loads((a.pages/roster[ident]["path"]).read_text())
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    rev=subprocess.check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip()
    meta={"experiment":"released trade policy ablation; diagnostic only","ruleset":"classic-knight-preroll-v1",
          "rules":{"opponents":[ident,"graph-imitation","planning"],"order":"board offset mod 6",
                   "focal_seats":4,"boards_per_panel":boards,"panel_starts":seeds,
                   "conservative_veto":"all three rivals veto net card losses on acceptance, confirmation or counters"},
          "pages_revision":rev,"graph_sha256":sha256(graph).hexdigest(),"focal_config":config,
          "factor_order":["counters","opening_offers"],"variants":{k:list(v) for k,v in FACTORS.items()}}
    if a.output.exists():
        r=json.loads(a.output.read_text())
        if r["meta"]!=meta:raise ValueError("Different diagnostic settings")
        if r.get("summary"):return
    else:
        r={"meta":meta,"results":{panel:{v:[] for v in FACTORS} for panel in seeds}}
    have={(p,v):{row[0] for row in rows} for p,variants in r["results"].items() for v,rows in variants.items()}
    jobs=((p,v,s+j,j%len(ORDERS)) for p,s in seeds.items() for j in range(boards) for v in FACTORS
          if s+j not in have[p,v])
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),config,graph)) as pool:
        for i,(p,v,row) in enumerate(pool.map(play,jobs,chunksize=2),1):
            r["results"][p][v].append(row)
            if i%96==0:
                save(a.output,r)
                print(p,i,flush=True)
    for p,variants in r["results"].items():
        for rows in variants.values():
            rows.sort()
            if [row[0] for row in rows]!=list(range(seeds[p],seeds[p]+boards)):
                raise ValueError("Incorrect board coverage")
            if any(row[3] for row in rows):raise ValueError("Unfinished diagnostic games")
    r["summary"]={p:panel_report(v) for p,v in r["results"].items()}
    save(a.output,r)
    print(json.dumps(r["summary"]),flush=True)

if __name__=="__main__":main()
