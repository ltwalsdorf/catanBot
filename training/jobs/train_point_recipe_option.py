"""Price ability to fund either point recipe jointly, instead of picking one in advance."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

from board import TILES
from simulator import Action,COSTS,covers
from planning_certified_finish import advance,initial,score
from planning_economy_beam import access
from train_expert_disagreement import locked
from train_recent_pooled_economic_rank import dice,memory,sampled_future
import train_robber_bank_ration_rank as ration
from train_planning_v2 import save
import train_coverage_first_rank as core
import train_graph_proposal_strata as framework

SEED=48647000
BOARDS=84
TAPES=8
POINT=("city","settlement")
KEYS=("seed","order","seat","strict")
WEIGHTS=tuple(6-abs(7-n) for n in range(2,13))
CAP=tuple(max(COSTS[k][j] for k in POINT) for j in range(5))


def payout(board,buildings,bank,robber,seat):
    ledger=[[[0]*4 for _ in range(5)] for _ in range(13)]
    for t,corners in enumerate(TILES):
        n,r=board.numbers[t],board.resources[t]
        if t!=robber and n:
            for q in corners:
                b=buildings[q]
                if b is not None:
                    ledger[n][r][b[0]]+=b[1]
    return [tuple(ration.pay_claims(claims,bank[j])[seat]
                  for j,claims in enumerate(ledger[n])) for n in range(2,13)]


def mass(hand,payments,eligible,rolls):
    # Fixed public stock at each projected roll, no trades/board changes. Seven
    # pays zero, but future robber movement and discards are not forecast here.
    buckets=Counter()
    for moved,w in zip(payments,WEIGHTS,strict=True):
        buckets[moved]+=w
    h=tuple(min(x,n) for x,n in zip(hand,CAP,strict=True))
    d={h:1}
    for _ in range(rolls):
        next_d=Counter()
        for s,w in d.items():
            for gain,prob in buckets.items():
                next_d[tuple(min(x+y,n) for x,y,n in zip(s,gain,CAP,strict=True))]+=w*prob
        d=next_d
    result=[0]*4
    for s,w in d.items():
        a,b=[k in eligible and covers(s,COSTS[k]) for k in POINT]
        result[0]+=w*a
        result[1]+=w*b
        result[2]+=w*(a or b)
        result[3]+=w*(a and b)
    return result


def capture(bot,v,a,step):
    if v.phase!="main" or a.kind not in POINT or max(v.scores)>=8 or not 3<=v.scores[v.seat]<=6:
        return None
    root=initial(v)
    allowed=[b for b in v.actions if b.kind in POINT]
    if len(allowed)<3:
        return None
    if max(bot.score(v,b) for b in allowed)>=100:
        return None
    rows={}
    for b in allowed:
        end=advance(root,v.seat,v.board,b)
        if score(end,v.seat)!=v.scores[v.seat]+1 or end.road_holder!=root.road_holder:
            continue
        allowed_after=set()
        if (v.seat,1) in end.buildings and end.buildings.count((v.seat,2))<4:
            allowed_after.add("city")
        if access(end.buildings,end.roads,v.seat):
            allowed_after.add("settlement")
        cal=mass(end.hand,payout(v.board,end.buildings,end.bank,v.robber,v.seat),allowed_after,4)
        rows[b]=dict(move=[b.kind,list(b.args)],projected=cal,prior=bot.score(v,b))
    if a not in rows:
        return None
    def key(b,joint):
        r=rows[b]
        m=r["projected"]
        return (m[2] if joint else max(m[:2]),r["prior"],b.kind,b.args)
    best=max(rows,key=lambda b:key(b,True))
    dedicated=max(rows,key=lambda b:key(b,False))
    if len({a,dedicated,best})<3 or rows[best]["projected"][2]<=rows[dedicated]["projected"][2]:
        return None
    return dict(step=step,turn=v.turn,arms=[rows[b] for b in (a,dedicated,best)])


def jobs():
    return [(SEED+i,i%6,p,s) for i in range(BOARDS) for p in range(4) for s in (False,True)]


def trace(keys):
    s=core.source(*keys)
    for i in range(20000):
        if s.game.winner is not None:
            return None,None
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and not guard and not locked(bot):
            p=capture(bot,v,a,i)
            if p:
                return p,s
        s.advance(a)
    raise ValueError("Unfinished natural game")


def census(keys):
    p,_=trace(keys)
    return {**dict(zip(KEYS,keys,strict=True)),"position":p}


def selection(rows):
    out=[]
    for strict in (False,True):
        used=set()
        for r in rows:
            if r["strict"]==strict and r["position"] and r["seed"] not in used:
                out.append(r);used.add(r["seed"])
                if len(used)==12:
                    break
    return out


def branch(s,a,t,seat):
    g=deepcopy(s,memory(s))
    g.game.dice=dice(t^0x326D59)
    sampled_future(g.game,t^0x326D3A)
    start=g.game.turn
    g.advance(a)
    own=None
    paths=set()
    built=False
    for _ in range(20000):
        if g.game.winner is not None:
            return [int(g.game.winner==seat),g.game.turn,own,sorted(paths),int(built)]
        b,v=g.decision()
        x=b.choose(v)
        if v.seat==seat and g.game.active==seat and g.game.turn>start:
            if own is None:
                own=g.game.turn
            if own==g.game.turn:
                paths.update(o.kind for o in v.actions if o.kind in POINT)
                built|=x.kind in POINT
        g.advance(x)
    raise ValueError("Unfinished continuation")


def label(r):
    p,g=trace(tuple(r[k] for k in KEYS))
    if p!=r["position"]:
        raise ValueError("Menu failed replay")
    moves=[Action(x["move"][0],tuple(x["move"][1])) for x in p["arms"]]
    ts=[r["seed"]*4096+r["seat"]*128+int(r["strict"])*64+i for i in range(TAPES)]
    return dict(row=r,tapes=ts,outcomes=[[branch(g,a,t,r["seat"]) for a in moves] for t in ts])


def metrics(rows,census_rows):
    out={}
    for strict in (False,True):
        c=Counter()
        c["coverage"]=sum(r["strict"]==strict and r["position"] is not None for r in census_rows)
        for r in rows:
            if r["row"]["strict"]!=strict:
                continue
            c["menus"]+=1
            for pair in r["outcomes"]:
                c["tapes"]+=1
                complete=all(z[2] is not None for z in pair)
                c["complete_horizons"]+=complete
                for k,z in zip(("natural","dedicated","option"),pair,strict=True):
                    c[k+"_wins"]+=z[0]
                    if complete:
                        c[k+"_any"]+=bool(z[3])
                        c[k+"_both"]+=len(z[3])==2
                        c[k+"_built"]+=z[4]
        out[str(int(strict))]=dict(c)
    return out


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    p=a.output
    init,pins=framework.setup()
    with ProcessPoolExecutor(7,initializer=core.core.init,initargs=init) as pool:
        c=list(pool.map(census,jobs(),chunksize=2))
        rows=list(pool.map(label,selection(c)))
    save(p,dict(seed=SEED,base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins=pins,job=sha256(Path(__file__).read_bytes()).hexdigest(),diagnostic=metrics(rows,c),
                files={k:core.write_raw(p.with_suffix(f".{k}.json.gz"),z)
                       for k,z in (("census",c),("labels",rows))}))
    print(metrics(rows,c),flush=True)


if __name__=="__main__":
    main()
