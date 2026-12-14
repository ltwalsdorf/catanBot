"""Fit a bilateral joint-dice counter-pricing head against a marginal control."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from audit_port_bridge import summary
from fit_dense_value import CONTROL,PIN
from planning_joint_trade import ARCH,policy
from run import Simulation,simulate
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

ARMS=dict(joint_light=(True,.9),joint_full=(True,2.4),marginal=(False,2.4))
PANELS=dict(fit_mixed=(17771000,36,"strong"),fit_strict=(17772000,30,"conservative"),
    screen=(17781000,108,"strong"),conservative=(17791000,108,"conservative"),
    mirror=(17801000,256,"mirror"),strong=(17811000,756,"strong"))

def init(root,c,graph):
    core.policy=policy
    core.init(root,c,graph)

def inspect(cfg,c,compare,job):
    mode,i,seed,p=job
    strict=mode=="strict";lineup=standard.ORDERS[i%6] if mode!="mirror" else ("incumbent",)*3
    s=Simulation(seed,core.seats_for(cfg,seed,p,lineup,strict),resource_observers=True)
    g=s.game;cnt=Counter();edits=[];pending=None
    for _ in range(20000):
        if g.winner is not None:break
        b,v=s.decision();a=b.choose(v)
        if v.seat==p:
            if b.last_certificate or b.last_winning_quote:
                assert not b.joint_info
                cnt["protected"]+=1
            if b.joint_info:
                orig,act,margin,ind,joint,n=b.joint_info
                assert a==act and orig.kind==a.kind=="counter"
                cnt["menus"]+=1
                cnt["joint_differs"]+=ind!=joint
                if act!=orig:
                    g.validate(a)
                    assert a.args[:2]==orig.args[:2]
                    cnt["edits"]+=1
                    cnt["raised_price" if sum(a.args[2])>sum(orig.args[2]) else "lowered_price"]+=1
                    pending=(g.turn,act.args)
                    edits.append([g.turn,orig.args,act.args,margin,ind.args,joint.args,n])
        before=len(g.events)
        s.advance(a)
        for ev in g.events[before:]:
            if ev.kind=="trade" and pending:
                o=ev.data[0]
                if pending==(g.turn,(o.target,o.give,o.take)) and o.maker==p:
                    cnt["changed_counter_confirmed"]+=1;pending=None
        if pending and g.turn!=pending[0]:pending=None
    assert g.winner is not None
    res=[dict(won=int(g.winner==p),**summary(g,p))]
    if compare:
        old,_=simulate(seed,bots=core.seats_for(c,seed,p,lineup,strict),resource_observers=True)
        assert old.winner is not None
        res.insert(0,dict(won=int(old.winner==p),**summary(old,p)))
    return dict(seed=seed,seat=p,order=i%6,counts=dict(cnt),edits=edits,games=res)

def audit(pool,cfg,c,start,n,mode,compare):
    data=list(pool.map(partial(inspect,cfg,c,compare),
              [(mode,i,start+i,p) for i in range(n) for p in range(4)],chunksize=2))
    counts=Counter();coverage=set();games=[Counter() for _ in data[0]["games"]]
    for r in data:
        counts.update(r["counts"])
        if r["edits"]:coverage.add((r["seat"],r["order"]))
        for x,y in zip(games,r["games"]):x.update(y)
    return dict(counts=dict(counts),coverage=len(coverage),games=list(map(dict,games)),rows=data)

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes();assert sha256(raw).hexdigest()==PIN
    c=json.loads(raw)
    cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    models={k:{**c,"architecture":ARCH,"joint_trade":dict(joint=j,mix=m,floor=.018)} for k,(j,m) in ARMS.items()}
    meta=dict(experiment=157,incumbent=CONTROL,incumbent_config_sha256=PIN,incumbent_config=c,
              simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              graph_sha256=sha256(graph).hexdigest(),ruleset="classic-knight-preroll-v1",
              strong_opponents=[CONTROL,"graph-imitation","planning"],arms=models,panels=PANELS,parameters=c["parameters"])
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        if "pilot" not in r:
            r["pilot"]={k:audit(pool,m,c,17769000,18,"mixed",False) for k,m in models.items()}
            save(a.output,r)
        print("Pilot",{k:(v["counts"],v["coverage"]) for k,v in r["pilot"].items()},flush=True)
        usable=[k for k,x in r["pilot"].items() if x["counts"].get("edits",0)>=8 and x["coverage"]>=6]
        ready=all(k in usable for k in ("joint_full","marginal")) and r["pilot"]["joint_full"]["counts"].get("joint_differs",0)>=5
        def panel(k,keys):
            seed,n,mode=PANELS[k]
            raw=k+"_raw"
            if raw not in r:
                r[raw]=core.run(pool,[(j,models[j]) for j in keys]+[("incumbent",c)],seed,n,mode,k+"_partial",a.output,r)
                r[k]={j:scores(rows) for j,rows in r[raw].items()}
                save(a.output,r)
                print(k,{j:s["wins"] for j,s in r[k].items()},flush=True)
            return r[raw]
        selected=None;diagnostic="joint_full"
        if ready:
            m=panel("fit_mixed",usable);s=panel("fit_strict",usable)
            results={}
            for k in usable:
                mm=paired(m[k],m["incumbent"])["gain"];ss=paired(s[k],s["incumbent"])["gain"]
                results[k]=dict(mixed=mm,strict=ss,weighted=.75*mm+.25*ss)
            r["fitness"]=results
            eligible=[k for k in usable if k.startswith("joint") and results[k]["mixed"]>0 and results[k]["strict"]>=-.04
                      and results[k]["weighted"]>max(0,results["marginal"]["weighted"])]
            if eligible:selected=max(eligible,key=lambda k:results[k]["weighted"])
            diagnostic=max((k for k in usable if k.startswith("joint")),key=lambda k:results[k]["weighted"])
        r.update(candidate=models[selected] if selected else None,diagnostic_candidate=models[diagnostic],diagnostic_label=diagnostic)
        if not ready:r["decision"]="reject: too few decisions distinguish shared dice from marginal control"
        elif not selected:r["decision"]="reject: joint counter pricing missed independent fitting floors"
        else:
            for k in ("screen","conservative","mirror","strong"):
                raw=panel(k,[selected]);seed,n,_=PANELS[k]
                r[k]=core.describe({"candidate":raw[selected],"incumbent":raw["incumbent"]},seed,n)
                save(a.output,r)
                d=r[k]["paired"];inf=any(x["unfinished"] for x in r[k]["summary"].values())
                if k=="screen":r["screen_failed"]=d["gain"]<.015 or inf
                if k=="conservative" and r["screen_failed"]:
                    r["decision"]="reject: screening";break
                if k=="mirror" and (d["ci95"][0]<=-.03 or inf):
                    r["decision"]="reject: mirror";break
                if k=="strong":r["decision"]="promote" if d["gain"]>=.02 and d["ci95"][0]>0 and not inf else "reject: strong"
        if "audit" not in r:
            r["audit"]={mode:audit(pool,models[selected or diagnostic],c,seed,18,mode,True)
                        for mode,seed in (("mixed",17821000),("strict",17821500),("mirror",17822000))}
    save(a.output,r)
    print(r["decision"],flush=True)

if __name__=="__main__":main()
