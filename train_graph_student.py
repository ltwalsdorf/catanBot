"""Validate graph imitation edits with a matched local-head control."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from audit_port_bridge import summary
from fit_dense_value import CONTROL,PIN
from planning_graph_student import ARCH,policy
from run import Simulation,simulate
from train_planning_v2 import paired,save,scores
import train_discard_horizon as runner
import validate_strong as standard

PANELS={"fit_mixed":(17611000,36,"strong"),"fit_strict":(17612000,30,"conservative"),
        "screen":(17621000,108,"strong"),"conservative":(17631000,108,"conservative"),
        "mirror":(17641000,256,"mirror"),"strong":(17651000,756,"strong")}
ARMS={"relation-low":("relation",.8),"relation-high":("relation",1.8),"local":("local",1.8)}


def init(root,control,graph):
    runner.policy=policy
    runner.init(root,control,graph)


def inspect(cfg,ctl,compare,job):
    mode,i,seed,p=job
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[i%6]
    strict=mode=="strict"
    sim=Simulation(seed,runner.seats_for(cfg,seed,p,lineup,strict),resource_observers=True)
    game=sim.game
    c=Counter();edits=[]
    for _ in range(20000):
        if game.winner is not None:break
        b,v=sim.decision();a=b.choose(v)
        if v.seat==p:
            if b.last_certificate or b.last_winning_quote:
                assert not b.student_info
                c["protected"]+=1
            if b.student_info:
                old,new,gain,n=b.student_info
                assert a==new and a.kind==old.kind and a in v.actions
                c["menus"]+=1
                if new!=old:
                    game.validate(new)
                    c["edits"]+=1;c["edits_"+v.phase+"_"+a.kind]+=1
                    edits.append([v.turn,v.phase,[old.kind,old.args],[new.kind,new.args],gain,n])
        sim.advance(a)
    assert game.winner is not None
    games=[dict(won=int(game.winner==p),**summary(game,p))]
    if compare:
        old,_=simulate(seed,bots=runner.seats_for(ctl,seed,p,lineup,strict),resource_observers=True)
        assert old.winner is not None
        games.insert(0,dict(won=int(old.winner==p),**summary(old,p)))
    return dict(seed=seed,seat=p,order=i%6,counts=dict(c),edits=edits,games=games)


def inspect_panel(pool,cfg,ctl,start,n,mode,compare):
    rows=list(pool.map(partial(inspect,cfg,ctl,compare),[(mode,i,start+i,p) for i in range(n) for p in range(4)],chunksize=2))
    changes=Counter();cov=Counter();games=[Counter() for _ in rows[0]["games"]]
    for r in rows:
        changes.update(r["counts"])
        if r["edits"]:cov[f'{r["seat"]}:{r["order"]}']+=len(r["edits"])
        for t,g in zip(games,r["games"]):t.update(g)
    return dict(counts=dict(changes),covered_cells=len(cov),coverage=dict(cov),games=list(map(dict,games)),rows=rows)


def main():
    a=ArgumentParser(description=__doc__)
    for field in ("pages","fit","output"):a.add_argument("--"+field,type=Path,required=True)
    a.add_argument("--workers",type=int,default=7)
    a=a.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes();assert sha256(raw).hexdigest()==PIN
    ctl=json.loads(raw)
    cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    fit=json.loads(a.fit.read_text())
    assert (fit["incumbent_sha256"],fit["graph_sha256"])==(PIN,sha256(graph).hexdigest())
    models={}
    for key,(name,mix) in ARMS.items():
        p=deepcopy(ctl);p.pop("experiment",None);p["architecture"]=ARCH
        p["graph_student"]={**fit["heads"][name]["pack"],"mix":mix}
        policy(1,0,p)
        models[key]=p
    meta=dict(experiment=155,objective="Relation-specific graph imitation from exact champion legal build placements; matched no-neighbor control",
        incumbent=CONTROL,incumbent_config=ctl,incumbent_config_sha256=PIN,
        graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        learning=fit,fit_configs=models,panels=PANELS,normal_dice=True,
        selection=dict(weights=[.75,.25],min_strict_gain=-.04),
        release_gates=dict(screen=.015,mirror_ci_low=-.03,strong_gain=.02,strong_ci_low=0))
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision"):return
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),ctl,graph)) as pool:
        if "pilot" not in r:
            r["pilot"]={k:inspect_panel(pool,m,ctl,17609000,12,"mixed",False) for k,m in models.items()}
            save(a.output,r)
        usable=[k for k in models if r["pilot"][k]["counts"].get("edits",0)>=8 and r["pilot"][k]["covered_cells"]>=6]
        print("Pilot", {k:(d["counts"],d["covered_cells"]) for k,d in r["pilot"].items()},flush=True)
        def panel(k,arms):
            rows=k+"_boards_raw"
            seed,n,mode=PANELS[k]
            if rows not in r:
                r[rows]=runner.run(pool,[(key,models[key]) for key in arms]+[("incumbent",ctl)],seed,n,mode,k+"_partial",a.output,r)
                r[k]={key:scores(data) for key,data in r[rows].items()}
                save(a.output,r)
                print(k,{name:result["wins"] for name,result in r[k].items()},flush=True)
            return r[rows]
        if usable:
            fm=panel("fit_mixed",usable);fs=panel("fit_strict",usable)
            m={k:paired(fm[k],fm["incumbent"])["gain"] for k in usable}
            s={k:paired(fs[k],fs["incumbent"])["gain"] for k in usable}
            score={k:.75*m[k]+.25*s[k] for k in usable}
        else:m=s=score={}
        r["fitting"]={k:{"mixed":m[k],"strict":s[k],"weighted":score[k]} for k in usable}
        relation=[k for k in usable if k.startswith("relation")]
        diagnostic=max(relation or ["relation-high"],key=lambda k:score.get(k,0))
        chosen=[k for k in relation if m[k]>0 and s[k]>=-.04 and score[k]>max(0,score.get("local",0))]
        candidate=max(chosen,key=score.get) if chosen else None
        r.update(candidate=models[candidate] if candidate else None,selected=candidate,
                 diagnostic_candidate=models[diagnostic],diagnostic_label=diagnostic)
        if not candidate:r["decision"]="reject: no graph recipe beat both champion and local control in fitting"
        else:
            def gate(k):
                rows=panel(k,[candidate]);seed,n,_=PANELS[k]
                r[k]=runner.describe({"candidate":rows[candidate],"incumbent":rows["incumbent"]},seed,n)
                save(a.output,r)
                return r[k]["paired"],any(z["unfinished"] for z in r[k]["summary"].values())
            q,u=gate("screen")
            gate("conservative")
            if q["gain"]<.015 or u:r["decision"]="reject: mixed screening floor"
            else:
                q,u=gate("mirror")
                if u or q["ci95"][0]<=-.03:r["decision"]="reject: mirror guard"
                else:
                    q,u=gate("strong")
                    r["decision"]="promote" if q["gain"]>=.02 and q["ci95"][0]>0 and not u else "reject: strong validation"
        if "audit" not in r:
            r["audit"]={mode:inspect_panel(pool,models[candidate or diagnostic],ctl,start,12,mode,True)
                        for mode,start in (("mixed",17661000),("strict",17661500),("mirror",17662000))}
        save(a.output,r)
        print(r["decision"],flush=True)
if __name__=="__main__":main()
