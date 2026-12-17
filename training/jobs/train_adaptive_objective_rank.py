"""Fit whether to use an economic objective for two legal decision windows."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from simulator import Action
from planning_certified_finish import initial
from train_project_menu_rank import pay
from collect_public_afterstate_menus import state,STATE
from train_distinct_turn_plans import memory,fit_pair,metrics,ready,TAPES
from train_coverage_first_rank import packed
from train_expert_disagreement import locked
from collect_future_world_teacher import sampled_future
from diagnose_dice_variance import dice
import train_coverage_first_rank as core
from collect_search_teacher import init
from fit_dense_value import CONTROL,PIN
from train_planning_v2 import save

DIRECTIONS=("expand","reserve")
KINDS=("city","settlement","buy","bank","road","end")


def allowed(v,a):
    return (v.phase=="main" and v.offer is None and a.kind in KINDS and a in v.actions
            and 3<=v.scores[v.seat]<=7 and max(v.scores)<9)


def value(z,k,kind):
    q=dict(zip(STATE,z,strict=True))
    point=q["score"]
    reserve=q["cards"]
    city=q["eligible_city"]/(1+q["gap_city"])
    dev=q["eligible_buy"]/(1+q["gap_buy"])
    if k=="expand":
        return (1.25*point+2.6*q["production"]+.7*min(q["settlement_sites"],2)
                + .19*q["port_discount"]+.14*min(reserve,7)-.11*q["discard_excess"]+.3*(kind=="buy"))
    return (1.55*point+1.5*city+.85*dev+.36*q["production"]
            +.19*min(reserve,7)-.15*q["discard_excess"]+1.02*(kind=="buy"))


def alternatives(bot,v,a,want):
    if not allowed(v,a) or not want:
        return {}
    legal=[j for j in v.actions if j.kind in KINDS]
    if len({b.kind for b in legal})<2 or any(bot.score(v,j)>=100 for j in legal):
        return {}
    start=initial(v)
    options={}
    for j in legal:
        node=start if j.kind=="end" else pay(v,start,j)
        f=state(v,node,j.kind=="buy")
        if f[0]>=10:
            return {}
        options[j]=f
    ret={}
    for objective in want:
        b=max(legal,key=lambda j:(value(options[j],objective,j.kind),j==a,j.kind,j.args))
        if b.kind==a.kind or value(options[b],objective,b.kind)-value(options[a],objective,a.kind)<.025:
            continue
        ret[objective]=(b,[v.turn/100,v.scores[v.seat]/10,max(v.scores)/10,
                          sum(v.hand)/12,int(objective=="reserve"),
                          *(y-x for x,y in zip(options[a],options[b],strict=True))])
    return ret


def capture(bot,v,a,want,i):
    return {k:dict(step=i,turn=v.turn,actions=[packed(a),packed(b)],x=x)
            for k,(b,x) in alternatives(bot,v,a,want).items()}


def census_job(args):
    seed,order,seat,strict=args
    sim=core.source(*args)
    menus={}
    observed=set()
    for i in range(20000):
        if sim.game.winner is not None or len(menus)==len(DIRECTIONS):
            return dict(seed=seed,order=order,seat=seat,strict=strict,menus=menus)
        bot,v=sim.decision()
        prior=locked(bot)
        a=bot.choose(v)
        if v.seat==seat and v.turn not in observed and not prior and not locked(bot) and allowed(v,a):
            observed.add(v.turn)
            menus.update(capture(bot,v,a,[k for k in DIRECTIONS if k not in menus],i))
        sim.advance(a)
    raise ValueError("Unfinished source")


def branch(sim,first,tape,seat,objective=None):
    s=deepcopy(sim,memory(sim))
    g=s.game
    start=g.turn
    g.dice=dice(tape ^ 0x323109)
    sampled_future(g,tape ^ 0x323AD19)
    g.validate(first)
    s.advance(first)
    tried=False
    edits=0
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),g.turn],edits
        bot,v=s.decision()
        prior=locked(bot)
        a=bot.choose(v)
        if objective and not tried and v.seat==seat and v.turn>start and not prior and not locked(bot) and allowed(v,a):
            tried=True
            new=alternatives(bot,v,a,(objective,)).get(objective)
            if new:
                a=new[0]
                g.validate(a)
                edits=1
        # Only the next own turn is eligible. Do not apply the option after
        # a full extra rotation just because all decisions were locked.
        if g.turn>=start+8:
            tried=True
        s.advance(a)
    raise ValueError("Unfinished terminal")


def label(r):
    sim=core.source(*(r[k] for k in ("seed","order","seat","strict")))
    p=r["position"]
    for i in range(p["step"]+1):
        bot,v=sim.decision()
        prior=locked(bot)
        a=bot.choose(v)
        if i<p["step"]:
            sim.advance(a)
    objective=r["direction"]
    if v.seat!=r["seat"] or prior or locked(bot) or p!=capture(bot,v,a,[objective],i).get(objective):
        raise ValueError("Exact menu did not replay")
    k,args=p["actions"][1]
    b=Action(k,tuple(args))
    ti=((r["seed"]*4+r["seat"])*20000+i)*16
    tapes=list(range(ti,ti+TAPES))
    rows=[[branch(sim,a,j,r["seat"]),branch(sim,b,j,r["seat"]),branch(sim,b,j,r["seat"],objective)] for j in tapes]
    return {**r,"position":{**p,"tapes":tapes,"rollouts":[[x[0] for x in row] for row in rows],
                           "second_edits":[row[2][1] for row in rows]}}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=34247000)
    p.add_argument("--boards",type=int,default=36)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<1000 or a.boards%6:
        p.error("Use complete order blocks")
    docs=Path("docs")
    cat={j["id"]:j for j in json.loads((docs/"bots.json").read_text())}
    champion=(docs/cat[CONTROL]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champion).hexdigest()!=PIN:
        raise ValueError("Wrong incumbent")
    meta=dict(seed=a.seed,boards=a.boards,tapes=TAPES,champion_sha256=PIN,
              graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),base=check_output(["git","rev-parse","HEAD"],text=True).strip())
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champion),graph)) as pool:
        census={}
        for f,shift in (("fit",0),("hold",2000)):
            jobs=[(a.seed+shift+i,i%6,s,b) for i in range(a.boards) for b in (False,True) for s in range(4)]
            census[f]=list(pool.map(census_job,jobs))
            print("census",f,len(census[f]),flush=True)
        gate,chosen=core.schedule(census)
        report=dict(meta=meta,gate=gate,census_sha256=core.write_raw(a.output.with_suffix(".census.json.gz"),census),
                    labelled=bool(chosen),diagnostic_pass=False)
        if chosen:
            z={}
            for f in ("fit","hold"):
                z[f]=list(pool.map(label,chosen[f]))
                print("labelled",f,len(z[f]),flush=True)
                if f=="fit":
                    models={k:fit_pair(z[f],i) for i,k in enumerate(("incumbent","first_only"))}
                    mp=a.output.with_suffix(".model.json")
                    save(mp,models)
            report.update(rollouts_sha256=core.write_raw(a.output.with_suffix(".rollouts.json.gz"),z),
                          model_sha256=sha256(mp.read_bytes()).hexdigest(),hold=metrics(z["hold"],models))
            report["diagnostic_pass"]=ready(report["hold"])
    save(a.output,report)
    print("done",report["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
