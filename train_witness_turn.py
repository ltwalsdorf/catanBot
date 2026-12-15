"""Train guarded completion of a turn witness versus the same first move with greedy continuation."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
import json

from audit_port_bridge import summary
from fit_dense_value import CONTROL,PIN
from planning_witness_turn import ARCH,policy,make
from survey_midgame_branches import snapshot
from planning_certified_finish import initial
from random import Random
from run import Simulation
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

WEIGHTS=(.08,.40)
PILOT_START=20647000
PILOT_BOARDS=36
MIN_CONTRAST=12
PANELS=dict(fit_mixed=(20651000,24,"strong"),fit_strict=(20652000,18,"conservative"),
    screen=(20661000,108,"strong"),conservative=(20671000,108,"conservative"),
    mirror=(20681000,256,"mirror"),strong=(20691000,756,"strong"))


def init(root,c,g):
    core.policy=policy
    core.init(root,c,g)


def audit(arms,job):
    mode,i,seed,p=job
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[i%6]
    out={}
    for key,cfg in arms:
        sim=Simulation(seed,core.seats_for(cfg,seed,p,lineup,mode=="strict"),resource_observers=True)
        g=sim.game;trace=[];t=Counter()
        for _ in range(20000):
            if g.winner is not None:break
            b,v=sim.decision();a=b.choose(v)
            if v.seat==p and getattr(b,"witness_info",None):
                prior,revised,plan,target,margin=b.witness_info
                assert revised==a
                assert v.phase=="main" and not b.last_certificate and not b.last_winning_quote
                t["menus"]+=1
            if v.seat==p and getattr(b,"followed",False):t["followed"]+=1
            if v.seat==p and getattr(b,"cancelled",False):t["cancelled"]+=1
            if v.seat==p and getattr(b,"witness_info",None):
                if a!=prior:
                    g.validate(a);t["edits"]+=1
                    trace.append([v.turn,[prior.kind,prior.args],[a.kind,a.args],round(margin,7),[[x.kind,x.args] for _,x in plan]])
            sim.advance(a)
        assert g.winner is not None
        out[key]=dict(won=int(g.winner==p),trace=trace,**t,**summary(g,p))
    return [seed,i%6,p,mode,out]


def realized(sim,p,a,plan,target,mode):
    s=snapshot(sim)
    g=s.game
    b=s.bots[p]
    t=g.turn
    vp=g.score(p,False)
    b.collect=False;b.witness_turn=t
    b.pending=plan[1:] if mode=="commit" else ()
    trace=[]; reached=False;followed=0
    s.advance(a)
    for _ in range(200):
        if g.turn!=t or g.winner is not None:break
        reached|=initial(g.view(seat=p))==target
        q,v=s.decision()
        action=q.choose(v)
        trace.append([v.seat,action.kind,action.args])
        followed+=int(bool(getattr(q,"followed",False)))
        s.advance(action)
    else:raise AssertionError("Unbounded pilot continuation")
    if g.winner==p:reached|=initial(g.view(seat=p))==target
    return dict(reached=reached,points=g.score(p,False)-vp,followed=followed,trace=trace)


def pilot(incumbent,job):
    seed,i,p=job
    bots=core.seats_for(incumbent,seed,p,standard.ORDERS[i%6],bool(i%2))
    bots[p]=make(seed*4+p,p,{**incumbent,"witness_turn":{"mode":"greedy","floor":.08}},True)
    sim=Simulation(seed,bots,resource_observers=True)
    g=sim.game;cnt=0;selected=None;rng=Random(seed*4+p+6)
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision();a=b.choose(v)
        if v.seat==p and b.witness_info:
            cnt+=1
            if rng.randrange(cnt)==0:
                assert b.witness_info[0]==a
                selected=(snapshot(sim),v.turn,b.witness_info)
        sim.advance(a)
    assert g.winner is not None
    if not selected:return [seed,i%6,p,cnt,None]
    ss,t,(old,a,path,target,margin)=selected
    args={k:realized(ss,p,a,path,target,k) for k in ("commit","greedy")}
    return [seed,i%6,p,cnt,dict(turn=t,margin=margin,first=[a.kind,a.args],
        target_path=[[x.kind,x.args] for _,x in path],outcomes=args)]


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--workers",type=int,default=7);a=p.parse_args()
    sha=lambda p:sha256(p.read_bytes()).hexdigest()
    model=a.pages/"models"/(CONTROL+".json")
    assert sha(model)==PIN
    incumbent=json.loads(model.read_text())
    cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    meta=dict(experiment=187,objective=__doc__,incumbent=CONTROL,incumbent_config=incumbent,
        incumbent_config_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha(Path("simulator.py")),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=PANELS,weights=WEIGHTS,audit_seed=20701000,
        pilot=[PILOT_START,PILOT_BOARDS,MIN_CONTRAST],
        design="Compare completing a positive same-turn witness versus same first edit with normal incumbent suffix. Require at least 12 sampled frozen starts with different continuations, plus a positive realized-leaf and point effect, before fit. Select by 75% ordinary and 25% strict matched fit gain, maximizing the worse of the two comparisons. Independent ordinary screen requires at least +1.5 percentage points. Strict diagnostic cannot rescue failure. Mirror and strong gates unchanged.")
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision") and "audit" in r:return
    variants={f"{mode}:{w}":{**incumbent,"architecture":ARCH,"witness_turn":{"mode":mode,"floor":w}}
              for mode in ("commit","greedy") for w in WEIGHTS}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),incumbent,graph)) as pool:
        def sample(k,models):
            seed,n,mode=PANELS[k];key=k+"_raw"
            if key not in r:
                r[key]=core.run(pool,list(models.items()),seed,n,mode,k+"_partial",a.output,r)
                r[k]={name:scores(rows) for name,rows in r[key].items()}
                save(a.output,r)
            print(k,{h:v["wins"] for h,v in r[k].items()},flush=True)
            return r[key]
        if "pilot_positions" not in r:
            jobs=[(PILOT_START+i,i,f) for i in range(PILOT_BOARDS) for f in range(4)]
            r["pilot_positions"]=list(pool.map(partial(pilot,incumbent),jobs,chunksize=2))
        stats={}
        for w in WEIGHTS:
            matched=[z[-1]["outcomes"] for z in r["pilot_positions"] if z[-1] and z[-1]["margin"]>w]
            stats[str(w)]=dict(cases=len(matched),
                action_difference=sum(x["commit"]["trace"]!=x["greedy"]["trace"] for x in matched),
                reached_commit=sum(x["commit"]["reached"] for x in matched),
                reached_greedy=sum(x["greedy"]["reached"] for x in matched),
                point_gain=sum(x["commit"]["points"]-x["greedy"]["points"] for x in matched),
                suffix_steps=sum(x["commit"]["followed"] for x in matched))
        keep=tuple(w for w in WEIGHTS if stats[str(w)]["action_difference"]>=MIN_CONTRAST
              and stats[str(w)]["reached_commit"]>stats[str(w)]["reached_greedy"]
              and stats[str(w)]["point_gain"]>0)
        r["pilot_results"]=stats
        save(a.output,r);print("pilot",stats,flush=True)
        if not keep:
            w=WEIGHTS[0]
            r.update(decision="reject: insufficient executed continuation uplift",selected_weight=w,
                candidate=None,diagnostic_candidate=variants[f"commit:{w}"],
                greedy_control=variants[f"greedy:{w}"],audit={})
            save(a.output,r);return
        variants={k:c for k,c in variants.items() if c["witness_turn"]["floor"] in keep}
        arms={**variants,"incumbent":incumbent}
        x=sample("fit_mixed",arms);y=sample("fit_strict",arms)
        def gain(w,k):
            name=f"commit:{w}"
            return .75*paired(x[name],x[k])["gain"]+.25*paired(y[name],y[k])["gain"]
        sel={str(w):{k:gain(w,k) for k in ("incumbent",f"greedy:{w}")} for w in keep}
        w=max(keep,key=lambda w:min(sel[str(w)].values()))
        cand,control=variants[f"commit:{w}"],variants[f"greedy:{w}"]
        r.update(selection=sel,selected_weight=w,diagnostic_candidate=cand,greedy_control=control,candidate=None)
        save(a.output,r);print("selection",w,sel,flush=True)
        if min(sel[str(w)].values())>0:
            for name in ("screen","conservative","mirror","strong"):
                cfg={"candidate":cand,"incumbent":incumbent}
                if name in ("screen","conservative"):cfg["control"]=control
                rows=sample(name,cfg);seed,n,_=PANELS[name]
                r[name]=core.describe({k:rows[k] for k in ("candidate","incumbent")},seed,n)
                if "control" in rows:
                    r[name].update(vs_control=paired(rows["candidate"],rows["control"]),control=scores(rows["control"]))
                save(a.output,r)
                d=r[name]["paired"];unfinished=any(z["unfinished"] for z in r[name]["summary"].values())
                if name=="screen":r["screen_failed"]=unfinished or d["gain"]<.015
                if name=="conservative" and r["screen_failed"]:
                    r["decision"]="reject: independent screen";break
                if name=="mirror" and (unfinished or d["ci95"][0]<=-.03):
                    r["decision"]="reject: mirror";break
                if name=="strong":
                    r["decision"]="promote" if not unfinished and d["gain"]>=.02 and d["ci95"][0]>0 else "reject: strong"
                    if r["decision"]=="promote":r.update(candidate=cand,parameters=cand["parameters"])
        else:r["decision"]="reject: confirmed continuation did not beat both fit controls"
        save(a.output,r)
        results={}
        for j,mode in enumerate(("mixed","strict","mirror")):
            jobs=[(mode,i,20701000+100*j+i,f) for i in range(12) for f in range(4)]
            data=list(pool.map(partial(audit,[("candidate",cand),("incumbent",incumbent),("control",control)]),jobs,chunksize=2))
            totals={k:Counter() for k in ("candidate","incumbent","control")}
            for _,_,_,_,game in data:
                for k,z in game.items():totals[k].update({key:v for key,v in z.items() if type(v)==int})
            results[mode]=dict(rows=data,totals={k:dict(z) for k,z in totals.items()})
            print(mode,{k:[z["won"],z["menus"],z["edits"]] for k,z in totals.items()},flush=True)
        r["audit"]=results
    save(a.output,r);print(r["decision"],flush=True)

if __name__=="__main__":main()
