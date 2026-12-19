"""Learn whether to restore settlement options after a rival closes the frontier."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from board import NEIGHBORS
from planning_economy_beam import access
from simulator import Action
import train_coverage_first_rank as core
from train_expert_disagreement import locked
from train_paired_sign_rank import fit, metrics
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
from train_road_portfolio_proposals import rates

SEED = 43547000
BOARDS = 108
CAP = {"fit":24,"hold":18}
MIN = {"fit":12,"hold":8}
TAPES = {"fit":6,"hold":8}
KEYS = ("seed","order","seat","strict")


def schedule(fold):
    seed=SEED+(2000 if fold=="hold" else 0)
    return [(seed+i,i%6,p,b) for i in range(BOARDS) for p in range(4) for b in (False,True)]


def public_loss(before,v):
    """Return previously accessible sites now closed by a new rival building."""
    after=set(access(v.buildings,v.roads,v.seat))
    lost=set(before["sites"])-after
    rival={i for i in range(len(v.buildings)) if i not in before["rival"] and
           v.buildings[i] is not None and v.buildings[i][0]!=v.seat}
    return after,sorted(q for q in lost if q in rival or rival.intersection(NEIGHBORS[q]))


def capture(bot,v,a,i,before,after,lost):
    if not lost or a.kind not in core.KINDS or a not in v.actions or max(v.scores)>=9:
        return None
    options=[]
    base=bot.score(v,a)
    if base>=100 or any(bot.score(v,m)>=100 for m in v.actions if m.kind in core.KINDS):
        return None
    for b in v.actions:
        if b.kind!="road":
            continue
        roads=list(v.roads)
        roads[b.args[0]]=v.seat
        added=sorted(set(access(v.buildings,tuple(roads),v.seat))-after)
        score=bot.score(v,b)
        if added and score>=base-8:
            quality=max(rates(v,q) for q in added)
            options.append((quality,len(added),score,b.args,b,added))
    if not options:
        return None
    quality,n,score,_,b,added=max(options)
    if b==a:
        return None
    root=core.initial(v)
    av,bv=[core.signature(v,m,root) for m in (a,b)]
    if max(av[0],bv[0])>=10:
        return None
    rival_sites=set().union(*(set(access(v.buildings,v.roads,k)) for k in range(4) if k!=v.seat))
    return dict(step=i,turn=v.turn,prior_end=before["step"],prior_turn=before["turn"],
                lost=lost,added=added,actions=[core.packed(a),core.packed(b)],
                x=[v.turn/100, v.scores[v.seat]/10,
                   max(v.scores[k] for k in range(4) if k!=v.seat)/10,
                   sum(v.hand)/12,len(lost),len(after),n,quality/18,
                   len(set(added)&rival_sites), (score-base)/10,
                   *[int(a.kind==k) for k in core.KINDS],
                   *[y-x for x,y in zip(av,bv,strict=True)]])


def trace(keys):
    s=core.source(*keys)
    seat=keys[2]
    before=None
    windows=losses=0
    for i in range(20000):
        if s.game.winner is not None:
            return None,s,windows,losses
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==seat and v.phase=="main" and v.offer is None:
            if before is not None and v.turn>=before["turn"]+4:
                if v.turn==before["turn"]+4:
                    windows+=1
                    after,lost=public_loss(before,v)
                    losses+=bool(lost)
                    if not guard and not locked(bot):
                        p=capture(bot,v,a,i,before,after,lost)
                        if p is not None:
                            return p,s,windows,losses
                # Do not wait for a later move in this turn.
                before=None
            if a.kind=="end":
                sites=access(v.buildings,v.roads,seat)
                before=(dict(step=i,turn=v.turn,sites=sites,
                             rival={j for j,x in enumerate(v.buildings) if x is not None and x[0]!=seat})
                        if sites else None)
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
            loss_windows=sum(x["losses"] for x in z), edit_games=sum(x["position"] is not None for x in z),
            edit_boards=len({x["seed"] for x in z if x["position"] is not None}),
            directions=dict(Counter(x["position"]["actions"][0][0]+">road" for x in z if x["position"])))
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
                report["decision"]="Advance to prospective screen" if report["gate"] else "Recovery ranker did not clear paired gate"
    save(a.output,report)


if __name__=="__main__":
    main()
