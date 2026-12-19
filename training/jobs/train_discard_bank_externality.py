"""Measure whether seven discards should avoid refilling rivals’ scarce resources."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from board import TILES
from planning_economy_beam import access
from simulator import Action, COSTS
import train_coverage_first_rank as core
from train_expert_disagreement import locked
from train_paired_sign_rank import fit, metrics
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
from planning_discard_horizon import portfolios
from planning_v2 import production

SEED = 43847000
BOARDS = 108
CAP = {"fit":24,"hold":18}
MIN = {"fit":12,"hold":8}
TAPES = {"fit":6,"hold":8}
KEYS = ("seed","order","seat","strict")


def schedule(fold):
    seed=SEED+(2000 if fold=="hold" else 0)
    return [(seed+i,i%6,p,b) for i in range(BOARDS) for p in range(4) for b in (False,True)]


def ledger(v,robber):
    due=[[[0]*5 for _ in range(4)] for _ in range(13)]
    for t,n in enumerate(v.board.numbers):
        if not n or t==robber:
            continue
        r=v.board.resources[t]
        for q in TILES[t]:
            b=v.buildings[q]
            if b is not None:
                due[n][b[0]][r]+=b[1]
    return due


def payout(due,bank):
    """Expected cards ×36 by seat, not assuming invisible hands or trades."""
    scores=[0]*4
    for n in range(2,13):
        for r,b in enumerate(bank):
            owed=[due[n][j][r] for j in range(4)]
            total=sum(owed)
            if total<=b:
                got=owed
            elif sum(x>0 for x in owed)==1:
                got=[min(x,b) for x in owed]
            else:
                got=(0,)*4
            for j in range(4):
                scores[j]+=(6-abs(7-n))*got[j]
    return scores


def gaps(hand,costs):
    return tuple(sum(max(0,y-x) for x,y in zip(hand,c,strict=True)) for c in costs)


def capture(v,a,i):
    if v.phase!="discard" or a.kind!="discard" or max(v.scores)>=9 or v.turn<8:
        return None
    if not any(b<4 for b in v.bank):
        return None
    p=v.seat
    # Treat both unchanged and moved-away robber conditions as scenarios, not forecasts.
    due=[ledger(v,r) for r in (v.robber,-1)]
    prod=production(v.board,v.buildings,v.robber)[p]
    rivals=[j for j in range(4) if j!=p]
    costs=[COSTS[k] for k in ("city","settlement","road","buy")]
    def eval(d):
        bank=tuple(x+y for x,y in zip(v.bank,d,strict=True))
        h=tuple(x-y for x,y in zip(v.hand,d,strict=True))
        panels=[payout(x,bank) for x in due]
        threat=[sum(a[j]*(1+int(v.scores[j]>=max(v.scores[k] for k in rivals))) for j in rivals)
                for a in panels]
        return h,gaps(h,costs),panels,threat
    before,bgap,ap,at=eval(a.args)
    opts=[]
    for d in portfolios(v):
        d=tuple(d)
        if a.args==d:continue
        hand=tuple(x-y for x,y in zip(v.hand,d,strict=True))
        if gaps(hand,costs)!=bgap:
            continue
        hand,_,bp,bt=eval(d)
        gain=[x-y for x,y in zip(at,bt,strict=True)]
        if min(gain)<0 or max(gain)<4 or any(b[p]<a[p] for a,b in zip(ap,bp,strict=True)):
            continue
        delta=tuple(x-y for x,y in zip(hand,before,strict=True))
        own=sum(x*min(1.,.25+prod[k]) for k,x in enumerate(delta))
        opts.append((min(gain),sum(gain),own,d,delta,bp))
    if not opts:return None
    _,_,_,d,delta,bp=max(opts)
    b=Action("discard",d)
    return dict(step=i,turn=v.turn,actions=[core.packed(a),core.packed(b)],
                hand=list(v.hand),bank=list(v.bank),gaps=list(bgap),payout_anchor=ap,payout_alt=bp,
                x=[v.turn/100,v.scores[p]/10,max(v.scores)/10,sum(v.hand)/16,
                   *bgap,*delta,*prod,
                   *[(y-x)/36 for u,w in zip(ap,bp,strict=True) for x,y in zip(u,w,strict=True)]])


def trace(keys):
    s=core.source(*keys)
    seat=keys[2]
    windows=low=0
    for i in range(20000):
        if s.game.winner is not None:
            return None,s,windows,low
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==seat and a.kind=="discard":
            windows+=1
            low+=min(v.bank)<4
            if not guard and not locked(bot):
                p=capture(v,a,i)
                if p is not None:
                    return p,s,windows,low
        s.advance(a)
    raise ValueError("Unfinished source")


def census(keys):
    p,_,w,l=trace(keys)
    return {**dict(zip(KEYS,keys,strict=True)),"position":p,"windows":w,"losses":l}

def select(rows,fold):
    out=[]
    for strict in (False,True):
        pool=[r for r in rows if r["strict"]==strict and r["position"] is not None]
        used=set()
        seat=Counter()
        order=Counter()
        picked=[]
        while len(picked)<CAP[fold]:
            valid=[r for r in pool if r["seed"] not in used]
            if not valid:
                break
            r=min(valid,key=lambda x:(seat[x["seat"]]+order[x["order"]],
                  sha256(f'{x["seed"]}/{x["seat"]}/{int(strict)}'.encode()).digest()))
            used.add(r["seed"])
            seat[r["seat"]]+=1
            order[r["order"]]+=1
            picked.append(r)
        if len(picked)<MIN[fold]:
            return []
        out.extend(picked)
    return out


def label(job):
    r,n=job
    p,s,w,l=trace(tuple(r[k] for k in KEYS))
    if (p,w,l)!=(r["position"],r["windows"],r["losses"]):
        raise ValueError("Fork differs from census")
    moves=[Action(k,tuple(args)) for k,args in p["actions"]]
    if moves[0]==moves[1]:
        raise ValueError("No actual policy difference")
    for a in moves:
        s.game.validate(a)
    ident=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+p["step"]
    tapes=list(range(ident*16,ident*16+n))
    outcomes=[[branch(s,a,k,r["seat"]) for a in moves] for k in tapes]
    return {**r,"position":{**p,"tapes":tapes,"rollouts":outcomes}}


def coverage(rows):
    return {str(int(b)):dict(games=len(z), windows=sum(x["windows"] for x in z),
            low_bank_windows=sum(x["losses"] for x in z), edit_games=sum(x["position"] is not None for x in z),
            edit_boards=len({x["seed"] for x in z if x["position"] is not None}),
            directions=dict(Counter("scarce-return" for x in z if x["position"])))
            for b in (False,True) for z in [[r for r in rows if r["strict"]==b]]}


def gate(m):
    return all(z["pooled_edits"]>=5 and z["pooled_lift"]>=max(0,z["always_lift"])+3
               and min(z["pooled_first"],z["pooled_second"])>=0 for z in m.values())


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    d=Path("docs")
    cat={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    config,graph=[(d/cat[k]["path"]).read_bytes() for k in (core.CONTROL,"graph-imitation")]
    if sha256(config).hexdigest()!=core.PIN:
        raise ValueError("Wrong anchor")
    report=dict(seed=SEED,boards=BOARDS,tapes=TAPES,files={},coverage={},gate=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins={k:sha256(b).hexdigest() for k,b in dict(champion=config,graph=graph,
                simulator=Path("simulator.py").read_bytes(),job=Path(__file__).read_bytes()).items()})
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,
                             initargs=(str(d/"runtime"),json.loads(config),graph)) as pool:
        for fold in ("fit","hold"):
            rows=list(pool.map(census,schedule(fold),chunksize=2))
            report["files"][fold+"_census"]=core.write_raw(a.output.with_suffix(f".{fold}-census.json.gz"),rows)
            report["coverage"][fold]=coverage(rows)
            chosen=select(rows,fold)
            print(fold,report["coverage"][fold],"selected",len(chosen),flush=True)
            if not chosen:
                report["decision"]=f"{fold}: insufficient distinct boards with an actual eligible change"
                break
            labels=list(pool.map(label,((r,TAPES[fold]) for r in chosen),chunksize=1))
            report["files"][fold+"_labels"]=core.write_raw(a.output.with_suffix(f".{fold}-labels.json.gz"),labels)
            if fold=="fit":
                m=fit(labels)
                path=a.output.with_suffix(".model.json")
                save(path,m)
                report["files"]["model"]=sha256(path.read_bytes()).hexdigest()
            report[fold]=metrics(labels,m)
            print(fold,report[fold],flush=True)
            if fold=="hold":
                report["gate"]=gate(report[fold])
                report["decision"]="Advance to prospective screen" if report["gate"] else "Discard return ranker did not clear paired gate"
    save(a.output,report)


if __name__=="__main__":
    main()
