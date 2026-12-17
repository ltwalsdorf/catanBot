"""Separate exact premium closure from terminal play, sampling reachable quote states."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from collect_move_rank_replicated import init
from collect_move_rank_trade_coverage import options, public_row
from fit_dense_value import CONTROL, PIN
from planning_premium_reply import projects, value
from resource_tracker import change
from run import Simulation
from simulator import bank_rate, covers
import train_discard_horizon as core
from train_planning_v2 import save
import validate_strong as standard

SEED=30747000
FEATURES=("price","buyer_cards","buyer_bank_rate","affordability","improves_project",
          "expected_project_gain","own_project_gain","own_score","buyer_score","turn","same_resource_payment")


def describe(bot,v,move,goals,own):
    buyer,give,payment=move.args
    rate=bank_rate(v.board.ports,v.buildings,buyer,give.index(1))
    beliefs=bot.beliefs(buyer)
    mass=sum(w for w in beliefs.values() if w>0)
    # Keep the full mass in the denominator as the bounded posterior is traversed.
    top=sorted(((h,w) for h,w in beliefs.items() if w>0),key=lambda x:-x[1])[:24]
    afford=appetite=delta=0.
    if mass:
        for h,w in top:
            if covers(h,payment):
                w/=mass
                gain=value(change(h,payment,give),goals)-value(h,goals)
                afford+=w
                appetite+=w*(gain>0)
                delta+=w*gain
    own_gain=value(change(v.hand,give,payment),own)-value(v.hand,own)
    return (sum(payment),v.hand_sizes[buyer],rate,afford,appetite,delta,own_gain,
            v.scores[v.seat],v.scores[buyer],v.turn,max(payment))


def replay_closure(sim,move,seat):
    memo={}
    for bot in sim.bots:
        model=getattr(getattr(bot,"bot",bot),"model",None)
        if model is not None:
            memo[id(model)]=model
    sim=deepcopy(sim,memo)
    g=sim.game
    offset=len(g.events)
    g.validate(move)
    sim.advance(move)
    for _ in range(24):
        if g.offer is None:
            break
        b,v=sim.decision()
        sim.advance(b.choose(v))
    else:
        raise RuntimeError("Nonterminal negotiation")
    accepted=confirmed=exact=False
    buyer,give,payment=move.args
    for e in g.events[offset:]:
        if e.kind=="accept" and e.data[0]==buyer:
            accepted=True
        if e.kind=="trade":
            o=e.data[0]
            confirmed|=seat in (o.maker,o.target)
            exact|=(o.maker,o.target,o.give,o.take)==(seat,buyer,give,payment)
    return int(accepted),int(confirmed),int(exact)


def collect(job):
    seed,i,seat,strict=job
    order=i%6
    start=(8,16,24,32)[(i//6+seat)%4]
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,seat,standard.ORDERS[order],strict),
                   resource_observers=True)
    seen=set()
    last=start-4
    contexts=[]
    for _ in range(20000):
        if sim.game.winner is not None:
            return dict(seed=seed,seat=seat,order=order,strict=strict,
                        hold=strict or i>=72,contexts=contexts)
        b,v=sim.decision()
        g=sim.game
        locked=bool(b.cert_queue) if v.seat==seat else False
        a=b.choose(v)
        o=v.offer
        if (v.seat==seat and len(contexts)<6 and v.turn>=last+4 and o is not None and
            o.target==seat and not locked and not b.last_certificate and not b.last_winning_quote and
            g.phase=="main" and max(v.scores)<9):
            moves=list(options(b,v,a,"incoming"))
            if (moves and a.kind=="counter" and sum(a.args[1])==1 and
                sum(a.args[2]) in (2,3) and a.args[0]==o.maker):
                moves.append(a)
            key=(o.maker,o.give,o.take,v.hand,v.hand_sizes[o.maker],v.scores)
            if moves and key not in seen:
                seen.add(key)
                last=v.turn
                goals,own=projects(v,o.maker),projects(v,seat)
                rows=[dict(public_row(v,m),x=describe(b,v,m,goals,own),label=replay_closure(sim,m,seat),
                           natural=m==a) for m in moves]
                contexts.append(rows)
        sim.advance(a)
    raise RuntimeError("Incomplete source game")


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    docs=Path("docs")
    i={r["id"]:r for r in json.loads((docs/"bots.json").read_bytes())}
    champ=(docs/i[CONTROL]["path"]).read_bytes()
    graph=(docs/i["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=PIN:
        raise ValueError("Wrong champion")
    jobs=[(SEED+strict*1000+i,i,s,strict)
          for strict,n in ((False,96),(True,24)) for i in range(n) for s in range(4)]
    rows=[]
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for r in pool.map(collect,jobs,chunksize=1):
            rows.append(r)
            if len(rows)%48==0:
                print(len(rows),"/",len(jobs),flush=True)
    z=a.output.with_suffix(".labels.json.gz")
    with z.open("wb") as raw,gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as out:
        out.write(json.dumps(rows,sort_keys=True,separators=(",",":")).encode())
    stats={}
    for name in ("fit","ordinary_hold","strict_hold"):
        games=[r for r in rows if name==("strict_hold" if r["strict"] else "ordinary_hold" if r["hold"] else "fit")]
        contexts=[c for r in games for c in r["contexts"]]
        quotes=[x for c in contexts for x in c]
        stats[name]=dict(games=len(games),boards=len({r["seed"] for r in games}),
                         contexts=len(contexts),quotes=len(quotes),exact=sum(x["label"][2] for x in quotes),
                         positive_contexts=sum(any(x["label"][2] for x in c) for c in contexts),
                         confirmed_any=sum(x["label"][1] for x in quotes),
                         accepted=sum(x["label"][0] for x in quotes))
    report=dict(seed=SEED,head=check_output(["git","rev-parse","HEAD"],text=True).strip(),
       champion_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),dataset_sha256=sha256(z.read_bytes()).hexdigest(),
       features=FEATURES,summary=stats)
    save(a.output,report)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
