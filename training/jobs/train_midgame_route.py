"""Learn a route at the first midgame turn from public event histories."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path
from random import Random
from subprocess import check_output
import json
import numpy as np
from audit_port_bridge import summary
from diagnose_dice_variance import dice
from fit_dense_value import CONTROL,PIN
from planning_midgame_route import ARCH,MODES,WIDTH,SNAP,START,policy,route,read
from run import Simulation
from survey_midgame_branches import snapshot
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

FLOORS=(0.,.025)
PANELS=dict(fit_mixed=(19751000,24,"strong"),fit_strict=(19752000,18,"conservative"),
    screen=(19761000,108,"strong"),conservative=(19771000,108,"conservative"),
    mirror=(19781000,256,"mirror"),strong=(19791000,756,"strong"))
TAPES=(0x5689ADD5,0x117027C3)

def init(root,c,g):
    core.policy=policy
    core.init(root,c,g)

def build(c,mode,w=None,floor=0.):
    return {**c,"architecture":ARCH,"midgame_route":{"mode":mode,"weights":w or [[0.]*WIDTH for _ in range(2)],"floor":floor}}

def trace(c,seed,i,p,mode):
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[i%6]
    sim=Simulation(seed,core.seats_for(c,seed,p,lineup,mode in ("strict","conservative")),resource_observers=True)
    g=sim.game;t=Counter();entry_board=None;entry_actions=None
    candidate=sim.bots[p]
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision();a=b.choose(v)
        if v.seat==p and getattr(b,"route_id",None) is not None:
            if entry_board is None:
                entry_board=tuple(v.buildings),tuple(v.roads),tuple(v.hand)
                entry_actions=sim.actions[:]
            if b.route_live:t["active_actions"]+=1;t["active_"+a.kind]+=1
        sim.advance(a)
    assert g.winner is not None
    result=dict(won=int(g.winner==p),**t,**summary(g,p))
    if entry_board is not None:
        result["features"]=candidate.route_context
        result[MODES[candidate.route_id]]=1
        result["pre_route_actions"]=len(entry_actions)
    return result,entry_board,entry_actions

def source(c,job):
    seed,i,p,fold,strict=job
    mode="strict" if strict else "mixed"
    rows=[trace(build(c,k),seed,i,p,mode) for k in MODES]
    # Every profile sees exactly the same seat-visible entry state and moves
    # up to choosing the route. Future plays and rewards are never runtime inputs.
    assert all(x[1:]==rows[0][1:] and x[0].get("features")==rows[0][0].get("features") for x in rows)
    x=rows[0][0].get("features",(0.,)*WIDTH)
    assert len(x)==WIDTH
    return dict(seed=seed,order=i%6,focal=p,fold=fold,strict=strict,features=x,
                outcomes=[z[0]["won"] for z in rows],pre_route_actions=rows[0][0].get("pre_route_actions",0))

def fit(rs):
    groups={k:[r for r in rs if r["fold"]==k] for k in ("fit","held")}
    X=np.array([r["features"] for r in groups["fit"]])
    Y=np.array([r["outcomes"] for r in groups["fit"]])
    D=Y[:,1:]-Y[:,:1]
    penalty=np.eye(WIDTH)*7.5;penalty[0,0]=.35
    w=np.linalg.solve(X.T@X+penalty,X.T@D).T.round(8).tolist()
    x=X[:,:SNAP];p=penalty[:SNAP,:SNAP]
    control=[z.tolist()+[0.]*(WIDTH-SNAP) for z in np.linalg.solve(x.T@x+p,x.T@D).T.round(8)]
    meta={k:dict(n=len(z),fixed=[sum(r["outcomes"][i] for r in z) for i in range(len(MODES))])
          for k,z in groups.items()}
    for k,rows in groups.items():
        for f in FLOORS:
            for mode,z in (("history",w),("snapshot",control)):
                ids=[route(read(dict(mode=mode,weights=z,floor=f)),r["features"]) for r in rows]
                meta[k][f"{mode}:{f}"]=dict(wins=sum(r["outcomes"][i] for r,i in zip(rows,ids)),
                                            routes=[ids.count(i) for i in range(len(MODES))])
    return w,control,meta

def audit(arms,job):
    mode,i,seed,p=job
    res={key:trace(c,seed,i,p,mode)[0] for key,c in arms}
    if "features" in res["candidate"] and "features" in res["control"]:
        assert res["candidate"]["features"]==res["control"]["features"]
    return [seed,i%6,p,mode,res]

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7);a=p.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes();assert sha256(raw).hexdigest()==PIN
    c=json.loads(raw);cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    meta=dict(experiment=178,objective=__doc__,incumbent=CONTROL,incumbent_config=c,incumbent_config_sha256=PIN,
        graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=PANELS,floors=FLOORS,modes=MODES,board_context_width=WIDTH,snapshot_width=SNAP,minimum_turn=START)
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision") and "audit" in r:return
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        if "source" not in r:
            jobs=[(seed+i,i,f,fold,strict) for seed,n,fold,strict in (
                (19747000,32,"fit",False),(19747500,14,"fit",True),
                (19749000,22,"held",False),(19749500,10,"held",True))
                for i in range(n) for f in range(4)]
            r["source"]=list(pool.map(partial(source,c),jobs,chunksize=2));save(a.output,r)
        w,static,r["context_fit"]=fit(r["source"])
        save(a.output,r);print("context fit",r["context_fit"],flush=True)
        arms={f"{k}:{f}":build(c,k,z,f) for k,z in (("history",w),("snapshot",static)) for f in FLOORS}
        def sample(k,models):
            seed,n,mode=PANELS[k];key=k+"_raw"
            if key not in r:
                r[key]=core.run(pool,list(models.items()),seed,n,mode,k+"_partial",a.output,r)
                r[k]={h:scores(v) for h,v in r[key].items()}
                save(a.output,r)
                print(k,{h:v["wins"] for h,v in r[k].items()},flush=True)
            return r[key]
        x=sample("fit_mixed",{**arms,"incumbent":c});y=sample("fit_strict",{**arms,"incumbent":c})
        sel={str(f):{j:.75*paired(x[f"history:{f}"],x[j])["gain"]+
                            .25*paired(y[f"history:{f}"],y[j])["gain"]
                          for j in ("incumbent",f"snapshot:{f}")} for f in FLOORS}
        f=max(FLOORS,key=lambda k:min(sel[str(k)].values()))
        cand,control=arms[f"history:{f}"],arms[f"snapshot:{f}"]
        r.update(selection=sel,diagnostic_candidate=cand,snapshot_control=control,candidate=None)
        save(a.output,r);print("selection",f,sel,flush=True)
        if min(sel[str(f)].values())>0:
            for name in ("screen","conservative","mirror","strong"):
                cfg={"candidate":cand,"incumbent":c}
                if name in ("screen","conservative"):cfg["control"]=control
                rows=sample(name,cfg);seed,n,_=PANELS[name]
                r[name]=core.describe({k:rows[k] for k in ("candidate","incumbent")},seed,n)
                if "control" in rows:r[name]["vs_control"]=paired(rows["candidate"],rows["control"])
                save(a.output,r)
                d=r[name]["paired"];unfinished=any(z["unfinished"] for z in r[name]["summary"].values())
                if name=="screen":r["screen_failed"]=unfinished or d["gain"]<.015
                if name=="conservative" and r["screen_failed"]:r["decision"]="reject: independent screen";break
                if name=="mirror" and (unfinished or d["ci95"][0]<=-.03):r["decision"]="reject: mirror";break
                if name=="strong":
                    r["decision"]="promote" if not unfinished and d["gain"]>=.02 and d["ci95"][0]>0 else "reject: strong"
                    if r["decision"]=="promote":r.update(candidate=cand,parameters=cand["parameters"])
        else:r["decision"]="reject: history-conditioned routing did not beat both fit controls"
        audit_results={}
        for j,mode in enumerate(("mixed","strict","mirror")):
            jobs=[(mode,i,19801000+100*j+i,f) for i in range(12) for f in range(4)]
            rr=list(pool.map(partial(audit,[("candidate",cand),("incumbent",c),("control",control)]),jobs,chunksize=2))
            calc={k:Counter() for k in ("candidate","incumbent","control")}
            for _,_,_,_,g in rr:
                for k,z in g.items():calc[k].update({key:v for key,v in z.items() if isinstance(v,int)})
            audit_results[mode]=dict(rows=rr,totals={k:dict(z) for k,z in calc.items()})
            print(mode,{k:[z["won"],z.get("expansion",0),z.get("development",0),z.get("active_actions",0)] for k,z in calc.items()},flush=True)
        r["audit"]=audit_results
    save(a.output,r);print(r["decision"],flush=True)
if __name__=="__main__":main()
