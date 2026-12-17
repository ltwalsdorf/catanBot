"""Fit economic alternatives by observable game standing on balanced fresh boards."""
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
from planning_v2 import production
from train_project_menu_rank import pay
from collect_public_afterstate_menus import STATE,state,stable
import train_adaptive_objective_rank as old
import train_distinct_turn_plans as common
from train_expert_disagreement import fit,locked,predict,TAPES
import train_coverage_first_rank as core
from collect_search_teacher import init
from fit_dense_value import CONTROL,PIN
from train_planning_v2 import save

BANDS=("close","trailing")
OBJECTIVES=("expand","reserve")
K=("city","settlement","buy","bank","road","end")
CAP={"fit":12,"hold":8}
FLOOR={"fit":8,"hold":6}
MARGIN=.035


def qualify(v,a):
    return old.allowed(v,a) and v.turn>=12 and v.scores[v.seat]>=4


def choose_direct(legal,a,values):
    rank=lambda b:(values[b],b==a,b.kind,b.args)
    eligible=[b for b in legal if b.kind!=a.kind]
    if not eligible:
        return None,False
    b=max(eligible,key=rank)
    if values[b]-values[a]<.025:
        return None,False
    prior=max(legal,key=rank)
    return b,prior.kind==a.kind


def banked_points(f):
    p=dict(zip(STATE,f,strict=True))
    return p["funded_city"] or p["funded_settlement"]


def capture(bot,v,a,i,ordinal):
    if not qualify(v,a):
        return {},[]
    legal=[b for b in v.actions if b.kind in K]
    if len({b.kind for b in legal})<2 or any(bot.score(v,b)>=100 for b in legal):
        return {},[]
    start=initial(v)
    base=state(v,start)
    root={b:state(v,start if b.kind=="end" else pay(v,start,b),b.kind=="buy") for b in legal}
    if any(q[0]>=10 for q in root.values()):
        return {},[]
    lag=max(v.scores[j] for j in range(4) if j!=v.seat)-v.scores[v.seat]
    band="trailing" if lag>=2 else "close"
    p=production(v.board,start.buildings,v.robber)
    prod_def=max(sum(p[j]) for j in range(4) if j!=v.seat)-sum(p[v.seat])
    ret={}; audit=[]
    for obj in OBJECTIVES:
        values={b:old.value(root[b],obj,b.kind) for b in legal}
        b,omitted=choose_direct(legal,a,values)
        if b is None:
            continue
        if banked_points(base) and a.kind in ("city","settlement") and b.kind not in ("city","settlement"):
            audit.append("preserved_funded_point")
            continue
        audit.append("runner_up" if omitted else "global_cross")
        delta=[y-x for x,y in zip(root[a],root[b],strict=True)]
        x=[v.turn/100,base[0]/10,base[4]/12,int(obj=="reserve"),
           *(int(a.kind==k) for k in K),*(int(b.kind==k) for k in K),*delta]
        extra=[lag/10,prod_def,int(band=="trailing"),base[2],
               delta[0]*lag,delta[1]*prod_def,delta[2]*lag,delta[4]*lag]
        ret[f"{band}:{obj}"]=dict(step=i,turn=v.turn,ordinal=ordinal,actions=[core.packed(a),core.packed(b)],
                x=x,extra=extra,runner_up=omitted)
    return ret,audit


def census_job(args):
    seed,order,seat,strict=args
    sim=core.source(*args)
    menus={}; occurrence=Counter()
    failed=set(); found_turn=set(); evidence=set()
    for i in range(20000):
        if sim.game.winner is not None:
            return dict(seed=seed,order=order,seat=seat,strict=strict,menus=menus,evidence=sorted(evidence))
        bot,v=sim.decision()
        prior=locked(bot)
        a=bot.choose(v)
        if v.seat==seat and not prior and not locked(bot) and qualify(v,a):
            occurrence[v.turn]+=1
            pair,cues=capture(bot,v,a,i,occurrence[v.turn])
            evidence.update(cues)
            if occurrence[v.turn]==1 and not pair:
                failed.add(v.turn)
            if pair:
                if v.turn in failed and v.turn not in found_turn:
                    evidence.add("later_after_empty_first")
                found_turn.add(v.turn)
                for key,q in pair.items():
                    old_menu=menus.get(key)
                    if old_menu is None or stable(*args,key,i)<stable(*args,key,old_menu["step"]):
                        menus[key]=q
        sim.advance(a)
    raise ValueError("Unfinished incumbent source")


def schedule(census):
    strata=[b+":"+o for b in BANDS for o in OBJECTIVES]
    counts={}; jobs={}
    for f,rows in census.items():
        counts[f]={}
        jobs[f]=[]
        for b in (False,True):
            groups={k:[r for r in rows if r["strict"]==b and k in r["menus"]] for k in strata}
            counts[f][str(b)]={k:len(pool) for k,pool in groups.items()}
            used=set()
            for k in sorted(strata,key=lambda k:(len(groups[k]),k)):
                choices=sorted(groups[k],key=lambda r:stable(f,k,r["seed"],r["seat"],b))
                seen=set()
                n=0
                while n<CAP[f]:
                    remaining=[r for r in choices if (r["seed"],r["seat"]) not in used]
                    if not remaining: break
                    r=next((r for r in remaining if r["seed"] not in seen),remaining[0])
                    seen.add(r["seed"])
                    used.add((r["seed"],r["seat"]))
                    jobs[f].append({s:r[s] for s in ("seed","order","seat","strict")}|
                                   {"direction":k,"position":r["menus"][k]})
                    n+=1
                if n<FLOOR[f] or len(seen)<FLOOR[f]//2:
                    jobs[f]=None
                    break
            if jobs[f] is None:
                break
    return counts,jobs if all(jobs.values()) else {}


def label(r):
    sim=core.source(*(r[k] for k in ("seed","order","seat","strict")))
    p=r["position"]
    for i in range(p["step"]+1):
        bot,v=sim.decision()
        prior=locked(bot)
        a=bot.choose(v)
        if i<p["step"]:
            sim.advance(a)
    if v.seat!=r["seat"] or prior or locked(bot) or p!=capture(bot,v,a,i,p["ordinal"])[0].get(r["direction"]):
        raise ValueError("Frozen action did not replay")
    k,args=p["actions"][1]
    b=Action(k,tuple(args))
    ti=((r["seed"]*4+r["seat"])*20000+i)*16
    tapes=list(range(ti,ti+TAPES))
    return {**r,"position":{**p,"tapes":tapes,
        "rollouts":[[common.branch(sim,(j,),k,r["seat"]) for j in (a,b)] for k in tapes]}}


def vec(p,context):
    return p["x"]+p["extra"] if context else p["x"]


def fit_model(rows,context):
    return fit([{**r,"position":{**r["position"],"x":vec(r["position"],context)}} for r in rows])


def metrics(rows,models):
    results={}
    for tag,strict in (("ordinary",False),("strict",True)):
        results[tag]={}
        for band in BANDS:
            totals=[Counter(n=0,incumbent=0,compact=0,context=0,always_alt=0) for _ in range(2)]
            edits=Counter(compact=0,context=0)
            positions=0
            for r in rows:
                if r["strict"]!=strict or not r["direction"].startswith(band+":"):
                    continue
                positions+=1
                p=r["position"]
                picks={k:int(predict(m,vec(p,k=="context"))>=MARGIN) for k,m in models.items()}
                edits.update(picks)
                for i,pair in enumerate(p["rollouts"]):
                    h=totals[int(i>=TAPES//2)]
                    h["n"]+=1
                    h["incumbent"]+=pair[0][0]
                    h["always_alt"]+=pair[1][0]
                    for k,v in picks.items():
                        h[k]+=pair[v][0]
            results[tag][band]=dict(positions=positions,edits=dict(edits),halves=[dict(h) for h in totals])
    return results


def ready(r):
    return all(v["trailing"]["edits"]["context"]>=6 and
        all(h["context"]>h["incumbent"] and h["context"]>=h["compact"] for h in v["trailing"]["halves"])
        and sum(h["context"]-h["incumbent"] for h in v["close"]["halves"])>=0 for v in r.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=34347000)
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
        gate,chosen=schedule(census)
        report=dict(meta=meta,gate=gate,census_sha256=core.write_raw(a.output.with_suffix(".census.json.gz"),census),
                    labelled=bool(chosen),diagnostic_pass=False)
        if chosen:
            z={}
            for f in ("fit","hold"):
                z[f]=list(pool.map(label,chosen[f]))
                print("labelled",f,len(z[f]),flush=True)
                if f=="fit":
                    models={k:fit_model(z[f],k=="context") for k in ("compact","context")}
                    mp=a.output.with_suffix(".model.json")
                    save(mp,models)
            report.update(rollouts_sha256=core.write_raw(a.output.with_suffix(".rollouts.json.gz"),z),
                          model_sha256=sha256(mp.read_bytes()).hexdigest(),hold=metrics(z["hold"],models))
            report["diagnostic_pass"]=ready(report["hold"])
    save(a.output,report)
    print("done",report["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
