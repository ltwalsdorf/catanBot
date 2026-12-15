"""Diagnose the broader market using offline labels; fit a public-only risk probe."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip,json
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean

from audit_premium_receipts import init
from fit_dense_value import CONTROL,PIN
from fit_loss_paths import logistic
from planning_fair_build import context,funds,position,risk
from planning_trade_defense import active_seat
from resource_tracker import change
from run import Simulation
from simulator import Action,covers
import train_discard_horizon as core
from train_planning_v2 import save
import validate_strong as standard

LOW=24356000
BOARDS=36
FIT=24


def collect(job):
    i,p,strict=job
    seed=LOW+i
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    g=sim.game
    census=Counter()
    rows=[]
    for _ in range(20000):
        if g.winner is not None:return dict(seed=seed,seat=p,census=census,rows=rows)
        b,v=sim.decision()
        try:a=b.choose(v)
        except KeyError as e:
            if e.args==(19,) and type(getattr(b,"bot",b)).__name__=="PpoBot":
                return dict(seed=seed,seat=p,censored=True,census={},rows=[])
            raise
        o=v.offer
        if v.seat==p and o and o.target==p and o.maker==active_seat(v) and o.maker!=p and sum(o.give)==sum(o.take)==1:
            census["fair_incoming"]+=1
            if Action("accept") in v.actions:
                census["payable"]+=1
                own=position(v.buildings,v.roads,p)
                before=funds(v.hand,own)
                after=funds(change(v.hand,o.take,o.give),own)
                census["broadens"]+=before<after
                census["broadens_"+a.kind]+=before<after
                census["policy_menu"]+=bool(context(v,a,b.cert_queue or b.last_certificate or b.last_winning_quote))
                r=risk(b,v)
                # Private rival hand strictly produces an offline outcome label.
                # The classifier features below never depend on it.
                rival=tuple(g.players[o.maker].cards)
                assert covers(rival,o.give)
                rk=position(v.buildings,v.roads,o.maker)
                y=int(bool(funds(change(rival,o.give,o.take),rk)-funds(rival,rk)))
                x=[1.,v.scores[o.maker]/10,v.hand_sizes[o.maker]/10,int("city" in rk),int("settlement" in rk),
                   v.development_sizes[o.maker]/5]
                rows.append([v.turn,x,r,y,a.kind])
        sim.advance(a)
    raise RuntimeError("unfinished economic diagnostic")


def fit(rows,feature):
    data=[(x+([r] if feature else []),y) for _,x,r,y,_ in rows if r is not None]
    n=len(data[0][0])
    w=[0.]*n
    for _ in range(300):
        g=[0.]*n
        for x,y in data:
            e=logistic(sum(s*t for s,t in zip(w,x)))-y
            for j,t in enumerate(x):g[j]+=e*t
        for j in range(n):w[j]-=.36*(g[j]/len(data)+(.02*w[j] if j else 0.))
    return w


def summarize(raw):
    train=[r for game in raw["ordinary"] if game["seed"]<LOW+FIT for r in game["rows"]]
    w={k:fit(train,k=="conditional_posterior") for k in ("public_only","conditional_posterior")}
    report={}
    for market,games in raw.items():
        counts=Counter()
        for r in games:counts.update(r["census"])
        held=[r for g in games if g["seed"]>=LOW+FIT for r in g["rows"]]
        pairs=[(x,r,y) for _,x,r,y,_ in held if r is not None]
        m={k:mean((logistic(sum(a*b for a,b in zip(z,x+([r] if k=="conditional_posterior" else []))))-y)**2
                  for x,r,y in pairs) for k,z in w.items()}
        def squared(x,r,y,k):
            z=w[k]
            return (logistic(sum(a*b for a,b in zip(z,x+([r] if k=="conditional_posterior" else []))))-y)**2
        by_board=defaultdict(list)
        opponents=defaultdict(list)
        for g in games:
            if g["seed"]<LOW+FIT:continue
            ordered=standard.ORDERS[(g["seed"]-LOW)%6]
            by_seat=dict(zip((p for p in range(4) if p!=g["seat"]),ordered))
            for t,x,r,y,_ in g["rows"]:
                if r is None:continue
                by_board[g["seed"]].append(squared(x,r,y,"public_only")-squared(x,r,y,"conditional_posterior"))
                opponents[by_seat[t%4]].append((x,r,y))
        gain=[mean(v) for v in by_board.values()]
        rng=Random(224)
        seq=sorted(mean(rng.choices(gain,k=len(gain))) for _ in range(3000))
        groups={k:dict(n=len(v),positives=sum(y for _,_,y in v),
            public_only=mean(squared(x,r,y,"public_only") for x,r,y in v),
            conditional_posterior=mean(squared(x,r,y,"conditional_posterior") for x,r,y in v),
            raw_posterior=mean((r-y)**2 for _,r,y in v)) for k,v in opponents.items()}
        by_reply=defaultdict(Counter)
        for g in games:
            for _,_,_,y,act in g["rows"]:
                by_reply[act]["all"]+=1
                by_reply[act]["new_rival_recipe_if_confirmed"]+=y
        report[market]=dict(census=counts,by_reply=by_reply,held_offers=len(held),covered=len(pairs),
            positives=sum(y for _,_,y in pairs),brier=m,raw_posterior=mean((r-y)**2 for _,r,y in pairs),
            by_opponent=groups,board_weighted_reduction=mean(gain),board_bootstrap_ci95=[seq[75],seq[2924]],
            censored_games=sum(g.get("censored",False) for g in games))
    return dict(training_offers=sum(x[2] is not None for x in train),weights=w,results=report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("pages","raw","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    f=a.pages/"models"/(CONTROL+".json")
    assert sha256(f.read_bytes()).hexdigest()==PIN
    cfg=json.loads(f.read_text())
    roster={m["id"]:m for m in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    raw={}
    with ProcessPoolExecutor(max_workers=7,initializer=init,initargs=(str(a.pages/"runtime"),cfg,graph)) as pool:
        for name,q in (("ordinary",False),("conservative",True)):
            raw[name]=list(pool.map(collect,((i,p,q) for i in range(BOARDS) for p in range(4)),chunksize=2))
    with a.raw.open("wb") as f,gzip.GzipFile(fileobj=f,mode="wb",mtime=0,filename="") as z:
        z.write((json.dumps(raw,sort_keys=True,separators=(",",":"))+"\n").encode())
    report=dict(summarize(raw),experiment="224-fair-risk",diagnostic_only=True,seed=LOW,boards=BOARDS,
        fit_boards=FIT,incumbent=CONTROL,incumbent_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),
        design="Inspect every natural, payable incoming 1:1 from the active rival, whether accepted, rejected, or countered. Label immediate increase in the rival's funded legal point recipes from the actual postulated exchange, not its eventual execution. Ridge logistic models share complete-case train and held rows; include the offer-conditioned hand-posterior feature only in the full model. Fit first 24 ordinary boards, test last 12 in each market. Small clustered retrospective diagnostic, no fitted playing policy.",
        raw=dict(path=str(a.raw),sha256=sha256(a.raw.read_bytes()).hexdigest()))
    save(a.output,report)
    print(report["training_offers"],report["results"],flush=True)

if __name__=="__main__":main()
