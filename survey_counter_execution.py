"""Compare a champion's proposed premium counter with accepting or declining the original."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean, stdev
from subprocess import check_output

from diagnose_dice_variance import dice
from fit_dense_value import CONTROL, PIN
from run import Simulation
from simulator import Action, Offer
from survey_midgame_branches import snapshot
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard

PANELS = dict(fit=(21747000,48), held=(21749000,48))
TAPES = (0x723A229D, 0x231B571B)
ARMS = ("counter","accept","reject")


def eligible(v,a):
    o=v.offer
    if (v.phase!="main" or o is None or o.target!=v.seat or max(v.scores)>=8 or
            a.kind!="counter" or len(a.args)!=3 or a.args[0]!=o.maker or
            not all(Action(kind) in v.actions for kind in ARMS)):
        return False
    return sum(a.args[1])==1 and sum(a.args[2]) in (2,3)


def quote_value(quote,focal):
    pay,receive=(quote.give,quote.take) if quote.maker==focal else (quote.take,quote.give)
    return sum(receive)-sum(pay)


def advance_negotiation(s,action,quote,focal):
    """Track the exact original or counter until its terms are replaced/closed."""
    g=s.game
    g.validate(action)
    start=len(g.events)
    s.advance(action)
    accepted=action.kind=="accept"
    if action.kind=="counter" and g.offer==quote:
        b,v=s.decision()
        answer=b.choose(v)
        accepted=answer.kind=="accept"
        s.advance(answer)
    if accepted and g.offer==quote:
        b,v=s.decision()
        s.advance(b.choose(v))
    closed=action.kind!="reject" and any(e.kind=="trade" and e.data==(quote,) for e in g.events[start:])
    return dict(accepted=accepted,closed=closed,net_cards=quote_value(quote,focal) if closed else 0)


def replay(start,action,quote,tape,focal):
    s=snapshot(start);g=s.game
    g.dice=dice(tape)
    turn,idx=g.turn,len(g.events)
    out=advance_negotiation(s,action,quote,focal)
    for _ in range(20000):
        if "near_builds" not in out and (g.turn>=turn+8 or g.winner is not None):
            out["near_builds"]=sum(e.kind=="build" and e.data[:2] in ((focal,"city"),(focal,"settlement"))
                                  for e in g.events[idx:])
        if g.winner is not None:
            return dict(out,won=int(g.winner==focal),end_turn=g.turn)
        b,v=s.decision()
        s.advance(b.choose(v))
    raise RuntimeError("Unfinished branch")


def game(cfg,job):
    i,seed,focal=job
    strict=bool((i//6 + focal)%2)
    s=Simulation(seed,core.seats_for(cfg,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    g=s.game
    rng=Random((seed*4+focal)^0x8E212A)
    n=0; saved=None; exposure=Counter()
    for _ in range(20000):
        if g.winner is not None:
            break
        b,v=s.decision()
        locked=bool(getattr(b,"cert_queue",()))
        a=b.choose(v)
        if v.seat==focal and eligible(v,a) and not (locked or b.last_certificate or b.last_winning_quote):
            g.validate(a)
            net=quote_value(v.offer,focal)
            cohort="pays" if net<0 else "even" if net==0 else "receives"
            exposure[cohort]+=1
            n+=1
            if rng.randrange(n)==0:
                saved=(snapshot(s),a,v.offer,cohort,tuple(v.scores),v.turn)
        s.advance(a)
    else:
        raise RuntimeError("Unfinished source")
    result=dict(seed=seed,focal=focal,strict=strict,exposure=dict(exposure),source_won=g.winner==focal)
    if saved:
        start,counter,offer,cohort,scores,turn=saved
        q=Offer(focal,*counter.args)
        acts=dict(counter=(counter,q),accept=(Action("accept"),offer),reject=(Action("reject"),offer))
        result["case"]=dict(cohort=cohort,scores=scores,turn=turn,
            original=[offer.maker,offer.target,offer.give,offer.take],
            counter=[q.maker,q.target,q.give,q.take],
            tapes=[(t,{name:replay(start,a,quote,t,focal) for name,(a,quote) in acts.items()})
                   for salt in TAPES for t in [(seed*4+focal)^salt]])
    return result


def report(rows):
    stats={}
    for strict in (False,True):
        for cohort in ("even","pays","receives"):
            key=f"{'strict' if strict else 'mixed'}:{cohort}"
            cells=[g for g in rows if g["strict"]==strict and g.get("case",{}).get("cohort")==cohort]
            sums={a:Counter() for a in ARMS}
            pair={}
            for a in ARMS:
                for b in ARMS:
                    if a==b:
                        continue
                    by_board=defaultdict(list)
                    delta=[0]*len(TAPES)
                    for g in cells:
                        for j,(_,z) in enumerate(g["case"]["tapes"]):
                            n=z[a]["won"]-z[b]["won"]
                            delta[j]+=n
                            by_board[g["seed"]].append(n)
                    ys=[mean(x) for x in by_board.values()]
                    mu=mean(ys) if ys else 0.
                    width=1.96*stdev(ys)/len(ys)**.5 if len(ys)>1 else 1.
                    pair[f"{a}:{b}"]=dict(boards=len(ys),gain=mu,ci95=[mu-width,mu+width],tape_net=delta)
            for g in cells:
                for _,z in g["case"]["tapes"]:
                    for a,x in z.items():
                        sums[a].update({k:v for k,v in x.items() if k!="end_turn"})
            stats[key]=dict(cases=len(cells),exposures=sum(g["exposure"].get(cohort,0) for g in rows
                                                        if g["strict"]==strict),
                            arms={k:dict(x) for k,x in sums.items()},paired=pair)
    return stats


def qualified(pair,held=False):
    return (pair["boards"]>=12 and pair["gain"]>=.02 and min(pair["tape_net"])>0
            and (not held or pair["ci95"][0]>0))


def contenders(stats,held=False):
    out={}
    for k,z in stats.items():
        for a in ("accept","reject"):
            contrasts=[z["paired"][f"{a}:{b}"] for b in ARMS if a!=b]
            if all(qualified(x,held) for x in contrasts):
                out[(k,a)]=min(x["gain"] for x in contrasts)*contrasts[0]["boards"]
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes()
    assert sha256(raw).hexdigest()==PIN
    cfg=json.loads(raw)
    cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_bytes())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    ckpt=a.output.with_suffix(".checkpoint.json")
    rows=json.loads(ckpt.read_bytes()) if ckpt.exists() else {}
    with ProcessPoolExecutor(a.workers,initializer=core.init,
                             initargs=(str(a.pages/"runtime"),cfg,graph)) as pool:
        for k,(start,n) in PANELS.items():
            dest=rows.setdefault(k,[])
            jobs=[(i,start+i,f) for i in range(n) for f in range(4)]
            assert [(x["seed"],x["focal"]) for x in dest]==[(s,f) for _,s,f in jobs[:len(dest)]]
            for x in pool.map(partial(game,cfg),jobs[len(dest):],chunksize=2):
                dest.append(x)
                if len(dest)%32==0:
                    save(ckpt,rows)
            save(ckpt,rows)
            print(k,len(dest),sum("case" in g for g in dest),flush=True)
    stats={k:report(x) for k,x in rows.items()}
    leads=contenders(stats["fit"])
    lead=max(leads,key=leads.get,default=None)
    replicated=lead is not None and lead in contenders(stats["held"],held=True)
    archive=a.output.with_suffix(".boards.json.gz")
    with archive.open("wb") as fp, gzip.GzipFile(fileobj=fp,mode="wb",filename="",mtime=0) as cooked:
        cooked.write(json.dumps(rows,sort_keys=True,separators=(",",":")).encode())
    save(a.output,dict(experiment=198,objective=__doc__,incumbent=CONTROL,incumbent_config_sha256=PIN,
                       ruleset="classic-knight-preroll-v1",simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
                       main=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                       docs_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
                       graph_sha256=sha256(graph).hexdigest(),panels=PANELS,tapes=TAPES,
                       opponents=[CONTROL,"graph-imitation","planning"],
                       design="One reservoir-sampled unprotected exact incumbent premium counter per seat-game where accepting the original is also legal. Force original counter, accept, or reject, then resume the same policies. Track exact trade acceptance and confirmation before the quote is replaced. Two fresh matched IID dice streams per case, clustered by board; these are local forks rather than promotion games.",
                       gate="Beats both other actions in at least 12 boards, +2 pp board mean, positive net on both tapes. Pick at most one regime/price/action on fit. Held also needs positive lower 95% board-cluster bounds for both contrasts.",
                       decision="replicated local contrast; candidate still untested" if replicated else "no replicated override of premium counter",
                       fit_lead=lead,replicated=replicated,results=stats,
                       archive=archive.name,gzip_sha256=sha256(archive.read_bytes()).hexdigest()))
    print("replicated",replicated,"fit lead",lead,flush=True)


if __name__=="__main__":
    main()
