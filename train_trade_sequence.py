"""Select a trade-before-build package against exactly matched build-first terms."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from audit_port_bridge import summary
from fit_dense_value import CONTROL,PIN
from planning_trade_sequence import ARCH,policy,package
from run import Simulation
from survey_midgame_branches import snapshot
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

PANELS=dict(fit_mixed=(18651000,30,"strong"),fit_strict=(18652000,24,"conservative"),
    screen=(18661000,108,"strong"),conservative=(18671000,108,"conservative"),
    mirror=(18681000,256,"mirror"),strong=(18691000,756,"strong"))
MARGINS=(0.,.65)

def init(root,c,graph):
    core.policy=policy;core.init(root,c,graph)

def model(c,order,margin):
    return {**c,"architecture":ARCH,"trade_sequence":{"order":order,"margin":margin}}

def first_pair(c,job):
    mode,i,seed,p=job
    lineup=standard.ORDERS[i%6]
    sim=Simulation(seed,core.seats_for(c,seed,p,lineup,mode=="strict"),resource_observers=True)
    g=sim.game
    for _ in range(20000):
        if g.winner is not None:return [seed,p,i%6,mode,None]
        b,v=sim.decision();a=b.choose(v)
        if v.seat==p and not b.last_certificate and not b.last_winning_quote:
            z=package(b,v,a,0.)
            if z:
                q,margin=z
                result={}
                for order in ("early","late"):
                    branch=snapshot(sim)
                    bg=branch.game
                    # Install a public-state wrapper only for the focal seat,
                    # inheriting the exact observed history, RNG and bot state.
                    from planning_trade_sequence import TradeSequenceBot
                    actor=branch.bots[p]
                    actor.__class__=TradeSequenceBot
                    actor.sequence=order,0.
                    actor.package_step=None
                    actor.pending_package=(v.turn,a,q)
                    if order=="early":actor.last_offer=v.turn
                    offset=len(bg.events)
                    move=q if order=="early" else a
                    bg.validate(move);branch.advance(move)
                    actions=[move]
                    for _ in range(64):
                        bot,w=branch.decision()
                        if bg.winner is not None or bg.turn!=v.turn:break
                        assert w.seat==p or bg.offer is not None
                        nxt=bot.choose(w)
                        branch.advance(nxt);actions.append(nxt)
                        if actor.package_step and actor.package_step[0]=="finish":break
                        if order=="late" and q in actions and bg.offer is None:break
                    else:raise RuntimeError("Quote package did not settle")
                    completed=a in actions and q in actions
                    events=bg.events[offset:]
                    accepted=sum(e.kind=="accept" and e.data[0]==q.args[0] for e in events)
                    confirms=sum(e.kind=="trade" and e.data[0].maker==p and
                                 (e.data[0].target,e.data[0].give,e.data[0].take)==q.args for e in events)
                    result[order]=dict(accepted=accepted, confirmed=confirms, terminal_package=bg.winner is not None, completed=completed)
                return [seed,p,i%6,mode,[v.turn,a.kind,a.args,q.args,margin,result]]
        sim.advance(a)
    raise RuntimeError("Unfinished source game")

def trace(cfgs,job):
    mode,i,seed,p=job
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[i%6]
    result={}
    for label,c in cfgs:
        sim=Simulation(seed,core.seats_for(c,seed,p,lineup,mode=="strict"),resource_observers=True)
        g=sim.game;counts=Counter();packages=[];pending=None
        for _ in range(20000):
            if g.winner is not None:break
            b,v=sim.decision();a=b.choose(v)
            if v.seat==p:
                if b.last_certificate or b.last_winning_quote:
                    assert not getattr(b,"package_step",None);counts["protected"]+=1
                step=getattr(b,"package_step",None)
                if step and step[0]=="start":
                    _,build,q,margin=step
                    pending=[v.turn,build.kind,build.args,q.args,margin,0,0,0]
                    packages.append(pending)
                if pending and pending[0]==v.turn:
                    pending[5]+=a.kind==pending[1] and a.args==pending[2]
                    pending[6]+=a.kind=="offer" and a.args==pending[3]
            n=len(g.events);sim.advance(a)
            if pending and pending[0]==g.turn:
                pending[7]+=sum(e.kind=="trade" and e.data[0].maker==p and
                                (e.data[0].target,e.data[0].give,e.data[0].take)==pending[3] for e in g.events[n:])
        assert g.winner is not None
        counts.update(packages=len(packages),reserved_builds=sum(x[5] for x in packages),
                      intended_quotes=sum(x[6] for x in packages),exact_confirms=sum(x[7] for x in packages))
        result[label]=dict(won=int(g.winner==p),**counts,**summary(g,p),package_rows=packages)
    return [seed,i%6,p,mode,result]

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes();assert sha256(raw).hexdigest()==PIN
    c=json.loads(raw);cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    meta=dict(experiment=167,objective=__doc__,incumbent=CONTROL,incumbent_config=c,
        incumbent_config_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=PANELS,margins=MARGINS)
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision"):return
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
                             initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        if "pilot" not in r:
            jobs=[(m,i,s+i,f) for m,s,n in (("mixed",18649000,24),("strict",18650000,18))
                               for i in range(n) for f in range(4)]
            r["pilot"]=list(pool.map(partial(first_pair,c),jobs,chunksize=2))
            r["pilot_summary"]={}
            for mode in ("mixed","strict"):
                eligible=[x[-1] for x in r["pilot"] if x[3]==mode and x[-1] is not None]
                t=r["pilot_summary"][mode]=dict(cases=len(eligible))
                matched=[x for x in eligible if all(x[-1][o]["completed"] for o in ("early","late"))]
                t["completed_both"]=len(matched)
                t["interrupted"]={side:sum(not x[-1][side]["completed"] for x in eligible) for side in ("early","late")}
                for k in ("accepted","confirmed"):
                    t[k]={side:sum(x[-1][side][k] for x in matched) for side in ("early","late")}
                    t[k]["different"]=sum(x[-1]["early"][k]!=x[-1]["late"][k] for x in matched)
            save(a.output,r)
        print("pilot",r["pilot_summary"],flush=True)
        grid={f"{order}:{m}":model(c,order,m) for m in MARGINS for order in ("early","late")}
        def sample(k,models):
            seed,n,mode=PANELS[k]; key=k+"_raw"
            if key not in r:
                r[key]=core.run(pool,list(models.items()),seed,n,mode,k+"_partial",a.output,r)
                r[k]={h:scores(v) for h,v in r[key].items()}
                save(a.output,r)
                print(k,{h:v["wins"] for h,v in r[k].items()},flush=True)
            return r[key]
        exposure=sum(p["completed_both"] for p in r["pilot_summary"].values())
        variation=sum(p["confirmed"]["different"] for p in r["pilot_summary"].values())
        m=0.
        fit={}
        if exposure>=24 and variation>=3:
            mixed=sample("fit_mixed",{**grid,"incumbent":c})
            strict=sample("fit_strict",{**grid,"incumbent":c})
            fit={str(m):dict(gain=.75*paired(mixed[f"early:{m}"],mixed["incumbent"])["gain"]+
                                  .25*paired(strict[f"early:{m}"],strict["incumbent"])["gain"],
                              ordering=.75*paired(mixed[f"early:{m}"],mixed[f"late:{m}"])["gain"]+
                                  .25*paired(strict[f"early:{m}"],strict[f"late:{m}"])["gain"])
                 for m in MARGINS}
            m=max(MARGINS,key=lambda t:min(fit[str(t)].values()))
        cand,control=grid[f"early:{m}"],grid[f"late:{m}"]
        r.update(selection=fit,diagnostic_candidate=cand,late_control=control,candidate=None)
        save(a.output,r)
        if fit and min(fit[str(m)].values())>0:
            for k in ("screen","conservative","mirror","strong"):
                arms={"candidate":cand,"incumbent":c}
                if k in ("screen","conservative"):arms["control"]=control
                rows=sample(k,arms);seed,n,_=PANELS[k]
                r[k]=core.describe({h:rows[h] for h in ("candidate","incumbent")},seed,n)
                if "control" in rows:r[k]["vs_control"]=paired(rows["candidate"],rows["control"])
                save(a.output,r)
                d=r[k]["paired"];unfinished=any(x["unfinished"] for x in r[k]["summary"].values())
                if k=="screen":r["screen_failed"]=(unfinished or d["gain"]<.015 or r[k]["vs_control"]["gain"]<=0)
                if k=="conservative" and r["screen_failed"]:r["decision"]="reject: independent screen";break
                if k=="mirror" and (unfinished or d["ci95"][0]<=-.03):r["decision"]="reject: mirror";break
                if k=="strong":
                    r["decision"]="promote" if not unfinished and d["gain"]>=.02 and d["ci95"][0]>0 else "reject: strong"
                    if r["decision"]=="promote":r.update(candidate=cand,parameters=cand["parameters"])
        else:r["decision"]="reject: matched chronology had inadequate outcome variation or fit"
        r["audit"]={}
        for j,mode in enumerate(("mixed","strict","mirror")):
            jobs=[(mode,i,18701000+100*j+i,f) for i in range(12) for f in range(4)]
            labels=[("early",cand),("incumbent",c),("late",control)]
            rs=list(pool.map(partial(trace,labels),jobs,chunksize=2))
            calc={k:Counter() for k,_ in labels}
            for _,_,_,_,g in rs:
                for k,z in g.items():calc[k].update({key:value for key,value in z.items() if isinstance(value,int)})
            r["audit"][mode]=dict(rows=rs,totals={k:dict(z) for k,z in calc.items()})
            print(mode,{k:[z["won"],z["packages"],z["exact_confirms"]] for k,z in calc.items()},flush=True)
    save(a.output,r)
    print(r["decision"],flush=True)
if __name__=="__main__":main()
