"""Find when using Road Building now beats reserving it for a later turn."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
from functools import partial
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean,stdev
from subprocess import check_output

from board import INCIDENT,NEIGHBORS
from diagnose_dice_variance import dice
from fit_dense_value import CONTROL,PIN
from run import Simulation
from simulator import Action,COSTS,covers
from survey_midgame_branches import snapshot
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard

CARD=Action("roads")
PANELS=dict(fit=(22447000,72),held=(22449000,48))
TAPES=(0x28ADCE31,0xA231FC90)
HORIZON=12


def frontier(buildings,roads,seat):
    if buildings.count((seat,1))>=5:
        return frozenset()
    return frozenset(i for i,x in enumerate(buildings) if x is None
                     and all(buildings[z] is None for z in NEIGHBORS[i])
                     and any(roads[e]==seat for e in INCIDENT[i]))


def locked(bot,v):
    return bool(bot.cert_queue and bot.cert_turn==v.turn and bot.cert_queue[0] in v.actions)


def opportunity(bot,v,a,pending):
    return (not pending and not bot.last_certificate and not bot.last_winning_quote and
            v.phase=="main" and v.offer is None and CARD in v.actions and max(v.scores)<8 and
            a.kind in ("roads","city","settlement","road","buy","bank","end","offer"))


def advance_card(s):
    g=s.game
    s.advance(CARD)
    steps=[]
    while g.phase=="free_road" and g.winner is None:
        b,v=s.decision()
        a=b.choose(v)
        assert a.kind in ("road","skip")
        s.advance(a)
        steps.append(a)
        assert len(steps)<=2
    return steps


def classify(start,view):
    p=view.seat
    current=frontier(view.buildings,view.roads,p)
    s=snapshot(start)
    edges=advance_card(s)
    g=s.game
    future=frontier(tuple(g.buildings),tuple(g.roads),p)
    new=future-current
    funded=bool(new and covers(view.hand,COSTS["settlement"]))
    return dict(cohort="funded_new_site" if funded else "future_site" if new else "no_new_site",
                old_sites=len(current),new_sites=sorted(new),already_funded_site=bool(current and covers(view.hand,COSTS["settlement"])),
                free_edges=[e.args[0] for e in edges if e.kind=="road"],
                flips_award=g.road_award==p and view.road_award!=p)


def replay(start,view,tape,play):
    s=snapshot(start);g=s.game;p=view.seat
    g.dice=dice(tape)
    turn,idx=g.turn,len(g.events)
    if play:
        advance_card(s)
    near=None;proof_allowed=False
    for _ in range(20000):
        if near is None and (g.winner is not None or g.turn>=turn+HORIZON):
            event=g.events[idx:]
            near=dict(builds=sum(e.kind=="build" and e.data[0]==p and e.data[1] in ("city","settlement") for e in event),
                      roads=sum(e.kind=="build" and e.data[0]==p and e.data[1]=="road" and any(e.data[-1]) for e in event),
                      points=g.score(p,True),road_holder=g.road_award==p)
        if g.winner is not None:
            return dict(won=int(g.winner==p),end_turn=g.turn,proof_allowed=proof_allowed,**near)
        b,v=s.decision()
        if not play and v.turn==turn and v.seat==p and CARD in v.actions:
            # Compare holding the card with a later proof exception. Using a
            # cloned preview prevents speculative choice state/RNG mutation.
            sb,sv=deepcopy(b),v
            before=locked(sb,sv)
            a=sb.choose(sv)
            if before or sb.last_certificate or sb.last_winning_quote:
                proof_allowed |= a==CARD
                a=b.choose(v)
            else:
                a=b.choose(replace(v,actions=tuple(x for x in v.actions if x!=CARD)))
                assert a!=CARD
        else:
            a=b.choose(v)
        s.advance(a)
    raise RuntimeError("Unfinished branch")


def game(cfg,job):
    i,seed,focal=job
    strict=bool((i//6+focal)%2)
    s=Simulation(seed,core.seats_for(cfg,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    g=s.game
    rng=Random((seed*4+focal)^0x5A81F34)
    saved=None;n=0
    counts=Counter()
    for _ in range(20000):
        if g.winner is not None:break
        b,v=s.decision()
        pending=(v.seat==focal and locked(b,v))
        candidate=(snapshot(s) if v.seat==focal and not pending and v.phase=="main"
                   and not v.offer and max(v.scores)<8 and CARD in v.actions else None)
        a=b.choose(v)
        if candidate is not None and opportunity(b,v,a,pending):
            baseline="now" if a==CARD else "hold"
            counts[baseline]+=1
            n+=1
            if rng.randrange(n)==0:
                saved=candidate,v,baseline,a
        s.advance(a)
    else:raise RuntimeError("Unfinished source")
    out=dict(seed=seed,focal=focal,strict=strict,exposures=dict(counts),source_won=g.winner==focal)
    if saved:
        branch,v,baseline,a=saved
        out["case"]=dict(turn=v.turn,baseline=baseline,anchor=[a.kind,a.args],scores=v.scores,
                         **classify(branch,v),
                         tapes=[[t,replay(branch,v,t,True),replay(branch,v,t,False)]
                                for salt in TAPES for t in [(seed*4+focal)^salt]])
    return out


def describe(rows):
    out={}
    for cohort in ("funded_new_site","future_site","no_new_site"):
        for baseline in ("now","hold"):
            data=[g for g in rows if (c:=g.get("case")) and c["cohort"]==cohort and c["baseline"]==baseline]
            boards=defaultdict(list)
            net=[0,0];ct=Counter()
            for g in data:
                c=g["case"]
                ct["strict"]+=g["strict"]
                ct["award_flip"]+=c["flips_award"]
                for j,(_,p,h) in enumerate(c["tapes"]):
                    ref,alt=(p,h) if baseline=="now" else (h,p)
                    gain=alt["won"]-ref["won"]
                    boards[g["seed"]].append(gain);net[j]+=gain
                    ct.update(base_wins=ref["won"],override_wins=alt["won"],proof_plays=h["proof_allowed"],
                              near_build_delta=alt["builds"]-ref["builds"],
                              near_paid_road_delta=alt["roads"]-ref["roads"],
                              road_award_delta=alt["road_holder"]-ref["road_holder"])
            a=[mean(values) for values in boards.values()]
            mu=mean(a) if a else 0.
            width=1.96*stdev(a)/len(a)**.5 if len(a)>1 else 1.
            out[cohort+":"+baseline]=dict(ct,cases=len(data),boards=len(a),tape_net=net,gain=mu,
                                         ci95=[mu-width,mu+width])
    return out


def eligible(z,held=False):
    return (z["boards"]>=12 and z["gain"]>=.02 and min(z["tape_net"])>0 and
            (not held or z["ci95"][0]>0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7);a=p.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes();assert sha256(raw).hexdigest()==PIN
    cfg=json.loads(raw)
    cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_bytes())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    ckpt=a.output.with_suffix(".checkpoint.json")
    rows=json.loads(ckpt.read_bytes()) if ckpt.exists() else {}
    with ProcessPoolExecutor(a.workers,initializer=core.init,
                             initargs=(str(a.pages/"runtime"),cfg,graph)) as pool:
        for k,(start,n) in PANELS.items():
            dst=rows.setdefault(k,[]);jobs=[(i,start+i,f) for i in range(n) for f in range(4)]
            assert [(z["seed"],z["focal"]) for z in dst]==[(s,f) for _,s,f in jobs[:len(dst)]]
            for z in pool.map(partial(game,cfg),jobs[len(dst):],chunksize=2):
                dst.append(z)
                if len(dst)%32==0:save(ckpt,rows)
            save(ckpt,rows)
            print(k,len(dst),sum("case" in z for z in dst),flush=True)
    metrics={k:describe(v) for k,v in rows.items()}
    fit={k:z for k,z in metrics["fit"].items() if eligible(z)}
    lead=max(fit,key=lambda k:fit[k]["gain"]*fit[k]["boards"],default=None)
    held=bool(lead and eligible(metrics["held"][lead],True))
    path=a.output.with_suffix(".boards.json.gz")
    with path.open("wb") as fp,gzip.GzipFile(fileobj=fp,mode="wb",filename="",mtime=0) as out:
        out.write(json.dumps(rows,sort_keys=True,separators=(",",":")).encode())
    save(a.output,dict(experiment=205,objective=__doc__,incumbent=CONTROL,incumbent_config_sha256=PIN,
         graph_sha256=sha256(graph).hexdigest(), simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
         main=check_output(["git","rev-parse","HEAD"],text=True).strip(),
         docs_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
         ruleset="classic-knight-preroll-v1",opponents=[CONTROL,"graph-imitation","planning"],
         panels=PANELS,tapes=TAPES,horizon=HORIZON,results=metrics,fit_lead=lead,replicated=held,
         decision="replicated local contrast, no strategy candidate yet" if held else "no replicated timing override",
         design="Reservoir-sampled one unprotected legal focal Road Building window per game, only after dice, clone before evaluating the ordinary choice to preserve offer bookkeeping. Two paired dice continuations, play now with normal free road choices vs reserve to next turn except protected proofs. Classify geometry with normal free placement choices on a cloned state before dice. Source: normal dice. Board cluster matched analysis; fit lead must clear +2 pp on >=12 boards and both tapes net positive; held also requires a positive lower 95% interval. No release test or runtime change.",
         archive=path.name,gzip_sha256=sha256(path.read_bytes()).hexdigest()))
    print("fit lead",lead,"replicated",held,flush=True)

if __name__=="__main__":
    main()
