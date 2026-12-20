"""Probe public recent resource requests while keeping the robber victim fixed."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

from board import RESOURCES,TILES
from simulator import Action
from train_expert_disagreement import locked
from train_recent_pooled_economic_rank import memory,dice,sampled_future
from train_planning_v2 import save
import train_coverage_first_rank as core
import train_graph_proposal_strata as framework

SEED=48447000
BOARDS=84
KEYS=("seed","order","seat","strict")
TAPES=8


def request(events,victim):
    """Last visible offer since victim's latest roll, invalidated by a city or actual trade."""
    for e in reversed(events):
        if e.kind in ("offer","trade"):
            o=e.data[0]
            if (e.kind=="trade" and victim in (o.maker,o.target)):
                return None
            if o.maker==victim and e.kind=="offer":
                wanted=[i for i,x in enumerate(o.take) if x]
                return wanted[0] if len(wanted)==1 and RESOURCES[wanted[0]] in ("wheat","ore") else None
        if e.data and e.data[0]==victim and (e.kind=="roll" or (e.kind=="build" and e.data[1]=="city")):
            return None
    return None


def capture(bot,v,a,step,events):
    target=a.args[1]
    if target is None or not 4<=v.scores[target]<=8 or max(v.scores)>=9:
        return None
    if v.scores[target]!=max(s for i,s in enumerate(v.scores) if i!=v.seat):
        return None
    resource=request(events,target)
    if resource is None or v.board.resources[a.args[0]]==resource:
        return None
    def block(tile,seat):
        return max(0,6-abs(7-v.board.numbers[tile]))*sum(
            b[1] for b in (v.buildings[q] for q in TILES[tile]) if b is not None and b[0]==seat)
    prior=bot.score(v,a)
    options=[]
    for b in v.actions:
        t,p=b.args
        if p!=target or v.board.resources[t]!=resource or block(t,v.seat)>block(a.args[0],v.seat):
            continue
        s=bot.score(v,b)
        if s>=prior-8 and max(s,prior)<100 and block(t,target)>=3:
            options.append((block(t,target),s,-t,b))
    if not options:
        return None
    b=max(options)[-1]
    return dict(step=step,turn=v.turn,victim=target,resource=resource,
                actions=[list(m.args) for m in (a,b)],blocked_pips=[block(m.args[0],target) for m in (a,b)])


def jobs():
    return [(SEED+i,i%6,p,s) for i in range(BOARDS) for p in range(4) for s in (False,True)]


def trace(keys):
    sim=core.source(*keys)
    for i in range(20000):
        if sim.game.winner is not None:
            return None,None
        bot,v=sim.decision()
        prior=locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and v.phase=="robber" and a.kind=="robber" and not prior and not locked(bot):
            # Actor-filtered visible events, including exactly the public trade receipt, not hand composition.
            recent=sim.game.view(0,seat=v.seat)
            p=capture(bot,v,a,i,recent.events)
            if p:
                return p,sim
        sim.advance(a)
    raise RuntimeError("Unfinished source")


def census(keys):
    p,_=trace(keys)
    return {**dict(zip(KEYS,keys,strict=True)),"position":p}


def choose(rows):
    out=[]
    for style in (False,True):
        seen=set()
        for r in rows:
            if r["strict"]==style and r["position"] and r["seed"] not in seen:
                out.append(r)
                seen.add(r["seed"])
                if len(seen)==12:
                    break
    return out


def branch(sim,args,p,key,seat):
    s=deepcopy(sim,memory(sim))
    g=s.game
    g.dice=dice(key^0x326D59)
    sampled_future(g,key^0x326D3A)
    victim,resource=p["victim"],p["resource"]
    first_city=g.buildings.count((victim,2))
    horizon=g.turn+((victim-seat)%4)
    paid=0
    city=None
    s.advance(Action("robber",tuple(args)))
    for _ in range(20000):
        if g.turn>horizon and city is None:
            city=int(g.buildings.count((victim,2))>first_city)
        if g.winner is not None:
            return [int(g.winner==seat),g.turn,paid,city]
        b,v=s.decision()
        a=b.choose(v)
        # Hidden receipts are used exclusively for scoring this offline outcome.
        before=g.players[victim].cards[resource] if city is None and a.kind=="roll" else None
        s.advance(a)
        if before is not None:
            paid+=max(0,g.players[victim].cards[resource]-before)
    raise ValueError("Unfinished continuation")


def label(r):
    p,s=trace(tuple(r[k] for k in KEYS))
    if p!=r["position"]:
        raise ValueError("Prefix mismatch")
    tapes=[r["seed"]*4096+r["seat"]*128+int(r["strict"])*64+i for i in range(TAPES)]
    return dict(row=r,tapes=tapes,outcomes=[
        [branch(s,a,p,k,r["seat"]) for a in p["actions"]] for k in tapes])


def metrics(rows,source):
    out={}
    for strict in (False,True):
        c=Counter()
        c["coverage"]=sum(r["strict"]==strict and r["position"] is not None for r in source)
        for r in rows:
            if r["row"]["strict"]!=strict:
                continue
            c["menus"]+=1
            for a,b in r["outcomes"]:
                c["tapes"]+=1
                c["natural_win"]+=a[0]
                c["request_win"]+=b[0]
                if a[3] is None or b[3] is None:
                    c["censored"]+=1
                else:
                    c["complete"]+=1
                    c["natural_receipt"]+=a[2]
                    c["request_receipt"]+=b[2]
                    c["natural_city"]+=a[3]
                    c["request_city"]+=b[3]
        out[str(int(strict))]=dict(c)
    return out


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    o=a.output
    init,pins=framework.setup()
    with ProcessPoolExecutor(7,initializer=core.core.init,initargs=init) as pool:
        data=list(pool.map(census,jobs(),chunksize=2))
        rows=list(pool.map(label,choose(data)))
    report=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=SEED,pins=pins,
                job=sha256(Path(__file__).read_bytes()).hexdigest(),diagnostic=metrics(rows,data),
                files={n:core.write_raw(o.with_suffix(f".{n}.json.gz"),z)
                       for n,z in (("census",data),("labels",rows))})
    save(o,report)
    print(report["diagnostic"],flush=True)


if __name__=="__main__":
    main()
