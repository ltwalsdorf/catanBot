"""Fit sequential production scoring vs the same forecast reusing payment cards."""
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
from planning_recipe_throughput import ARCH,policy
from run import Simulation
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

PANELS=dict(fit_mixed=(18751000,30,"strong"),fit_strict=(18752000,24,"conservative"),
    screen=(18761000,108,"strong"),conservative=(18771000,108,"conservative"),
    mirror=(18781000,256,"mirror"),strong=(18791000,756,"strong"))
SCALES=(2.,5.)

def init(root,c,graph):
    core.policy=policy;core.init(root,c,graph)

def cfg(c,consume,scale):
    return {**c,"architecture":ARCH,"recipe_throughput":{"consume":consume,"scale":scale}}

def pilot(c,job):
    i,seed,p=job
    sim=Simulation(seed,core.seats_for(c,seed,p,standard.ORDERS[i%6]),resource_observers=True)
    g=sim.game;c=Counter()
    for _ in range(20000):
        if g.winner is not None:return [seed,i%6,p,dict(c)]
        b,v=sim.decision();action=b.choose(v)
        if v.seat==p and b.throughput_info:
            anchor,_,paid,free,gap=b.throughput_info
            assert paid in v.actions and free in v.actions
            c.update(menus=1,paid_reorders=int(paid!=anchor),free_reorders=int(free!=anchor),
                     distinct=int(paid!=free),contrast=int(gap>.01))
            # Same-state exposure, with the incumbent trajectory retained.
            action=anchor
        sim.advance(action)
    raise RuntimeError("Unfinished pilot")

def audit(cfgs,job):
    mode,i,seed,p=job
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[i%6]
    result={}
    for n,c in cfgs:
        sim=Simulation(seed,core.seats_for(c,seed,p,lineup,mode=="strict"),resource_observers=True)
        g=sim.game;t=Counter();edits=[]
        for _ in range(20000):
            if g.winner is not None:break
            b,v=sim.decision();a=b.choose(v)
            if v.seat==p:
                if b.last_certificate or b.last_winning_quote:
                    assert not getattr(b,"throughput_info",None);t["proofs"]+=1
                q=getattr(b,"throughput_info",None)
                if q:
                    old,selected,paid,free,gap=q
                    assert a==selected and a in v.actions
                    t.update(menus=1,edits=int(old!=a),distinct=int(paid!=free))
                    if old!=a:edits.append([v.turn,a.kind,old.args,a.args,paid.args,free.args,gap])
            sim.advance(a)
        assert g.winner is not None
        result[n]=dict(won=int(g.winner==p),**t,**summary(g,p),edits_list=edits)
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
    meta=dict(experiment=168,objective=__doc__,incumbent=CONTROL,incumbent_config=c,
        incumbent_config_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=PANELS,scales=SCALES)
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision"):return
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
                             initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        if "pilot" not in r:
            rows=list(pool.map(partial(pilot,cfg(c,True,5.)),
                      [(i,18749000+i,f) for i in range(24) for f in range(4)],chunksize=2))
            counts=Counter()
            for _,_,_,d in rows:counts.update(d)
            r.update(pilot=rows,pilot_summary=dict(counts))
            save(a.output,r)
        print("pilot",r["pilot_summary"],flush=True)
        arms={f"{k}:{s}":cfg(c,k=="paid",s) for k in ("paid","free") for s in SCALES}
        def sample(k,models):
            seed,n,mode=PANELS[k];key=k+"_raw"
            if key not in r:
                r[key]=core.run(pool,list(models.items()),seed,n,mode,k+"_partial",a.output,r)
                r[k]={h:scores(v) for h,v in r[key].items()}
                save(a.output,r)
                print(k,{h:v["wins"] for h,v in r[k].items()},flush=True)
            return r[key]
        s=5.;fit={}
        if r["pilot_summary"].get("distinct",0)>=4:
            x=sample("fit_mixed",{**arms,"incumbent":c})
            y=sample("fit_strict",{**arms,"incumbent":c})
            for t in SCALES:
                label=f"paid:{t}"
                fit[str(t)]={base:.75*paired(x[label],x[base])["gain"]+
                                  .25*paired(y[label],y[base])["gain"]
                            for base in ("incumbent",f"free:{t}")}
            s=max(SCALES,key=lambda t:min(fit[str(t)].values()))
        cand,control=arms[f"paid:{s}"],arms[f"free:{s}"]
        r.update(selection=fit,diagnostic_candidate=cand,free_control=control,candidate=None)
        save(a.output,r)
        if fit and min(fit[str(s)].values())>0:
            for k in ("screen","conservative","mirror","strong"):
                configs={"candidate":cand,"incumbent":c}
                if k in ("screen","conservative"):configs["control"]=control
                rows=sample(k,configs);seed,n,_=PANELS[k]
                r[k]=core.describe({h:rows[h] for h in ("candidate","incumbent")},seed,n)
                if "control" in rows:r[k]["vs_control"]=paired(rows["candidate"],rows["control"])
                save(a.output,r)
                d=r[k]["paired"]; unfinished=any(z["unfinished"] for z in r[k]["summary"].values())
                if k=="screen":r["screen_failed"]=(unfinished or d["gain"]<.015 or r[k]["vs_control"]["gain"]<=0)
                if k=="conservative" and r["screen_failed"]:r["decision"]="reject: independent screen";break
                if k=="mirror" and (unfinished or d["ci95"][0]<=-.03):r["decision"]="reject: mirror";break
                if k=="strong":
                    r["decision"]="promote" if not unfinished and d["gain"]>=.02 and d["ci95"][0]>0 else "reject: strong"
                    if r["decision"]=="promote":r.update(candidate=cand,parameters=cand["parameters"])
        else:r["decision"]="reject: insufficient consumption-specific rank or matched fit"
        r["audit"]={}
        for j,mode in enumerate(("mixed","strict","mirror")):
            jobs=[(mode,i,18801000+100*j+i,f) for i in range(12) for f in range(4)]
            rs=list(pool.map(partial(audit,[("candidate",cand),("incumbent",c),("control",control)]),jobs,chunksize=2))
            calc={k:Counter() for k in ("candidate","incumbent","control")}
            for _,_,_,_,g in rs:
                for k,z in g.items():calc[k].update({key:v for key,v in z.items() if isinstance(v,int)})
            r["audit"][mode]=dict(rows=rs,totals={k:dict(z) for k,z in calc.items()})
            print(mode,{k:[z["won"],z["menus"],z["edits"],z["distinct"]] for k,z in calc.items()},flush=True)
    save(a.output,r)
    print(r["decision"],flush=True)
if __name__=="__main__":main()
