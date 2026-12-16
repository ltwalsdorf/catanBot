"""Train a short-horizon action-effect correction on paired intervened robber choices."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from subprocess import check_output

import numpy as np
from diagnose_dice_variance import dice
from fit_dense_value import CONTROL,PIN
from planning_recipe_denial import ARCH,SHORT,LONG,context,difference,evaluate,menu,policy,vector
from run import Simulation
from survey_midgame_branches import snapshot
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

SAMPLES=dict(fit_labels=(22047000,66),held_labels=(22049000,36),pilot=(22051000,24))
PANELS=dict(fit_mixed=(22052000,24,"strong"),fit_strict=(22053000,18,"conservative"),
            screen=(22061000,108,"strong"),conservative=(22071000,108,"conservative"),
            mirror=(22081000,256,"mirror"),strong=(22091000,756,"strong"))
GAINS=(4.,9.,16.)
TAPES=(0x3EC20971,0x1596CECF)
HORIZON=8


def init(runtime,cfg,graph):
    core.policy=policy
    core.init(runtime,cfg,graph)


def outcome(start,action,tape,focal,vp):
    s=snapshot(start)
    g=s.game
    g.dice=dice(tape)
    turn,i=g.turn,len(g.events)
    g.validate(action)
    s.advance(action)
    for _ in range(3000):
        if g.winner is not None or g.turn>=turn+HORIZON:
            by=[0]*4
            for e in g.events[i:]:
                if e.kind=="build" and e.data[1] in ("city","settlement"):
                    by[e.data[0]]+=1
            # Count actual scoring builds, including career-ending ones. This is
            # not a winning chance label and forecast does not see true holdings.
            rival=[j for j in range(4) if j!=focal]
            threat=sum(by[j]*(.5+.1*vp[j]) for j in rival)/3
            return by,by[focal]-threat,g.turn-turn
        b,v=s.decision();s.advance(b.choose(v))
    raise RuntimeError("Unfinished horizon")


def collect(cfg,forecast,job):
    i,seed,focal=job
    strict=bool((i//6+focal)%2)
    s=Simulation(seed,core.seats_for(cfg,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    g=s.game
    rng=Random((seed*4+focal)^0x264B5761)
    n=0;saved=None
    for _ in range(20000):
        if g.winner is not None:break
        b,v=s.decision();locked=bool(getattr(b,"cert_queue",()));a=b.choose(v)
        if v.seat==focal and a.kind=="robber":
            rows=menu(b,v,a,locked=locked)
            if rows:
                n+=1
                if rng.randrange(n)==0:
                    alt,scr=rng.choice(rows[1:])
                    g.validate(a);g.validate(alt)
                    ctx=context(b,v,forecast)
                    dx=difference(vector(v,alt,scr,ctx),vector(v,a,rows[0][1],ctx))
                    saved=snapshot(s),a,alt,dx,v.turn,v.scores
        s.advance(a)
    else:raise RuntimeError("Unfinished source")
    result=dict(seed=seed,focal=focal,strict=strict,menus=n)
    if saved:
        branch,a,b,dx,turn,vp=saved
        result.update(turn=turn,actions=[a.args,b.args],x=dx,
                      outcomes=[[t,outcome(branch,a,t,focal,vp),outcome(branch,b,t,focal,vp)]
                                for salt in TAPES for t in [(seed*4+focal)^salt]])
    return result


def arrays(rows,n):
    selected=[z for z in rows if "x" in z]
    x=np.asarray([z["x"][:n] for z in selected])
    y=np.asarray([np.mean([a[1]-b[1] for _,b,a in z["outcomes"]]) for z in selected])
    return x,y


def learn(rows,n):
    x,y=arrays(rows,n)
    scale=np.maximum(.06,np.sqrt(np.mean(x*x,axis=0)))
    z=x/scale
    ridge=.12*len(x)*np.eye(n)
    return [round(float(a),8) for a in np.linalg.solve(z.T@z+ridge,z.T@y)/scale]


def quality(rows,w):
    x,y=arrays(rows,len(w))
    p=x@w
    return dict(n=len(y),mse=float(np.mean((y-p)**2)),null_mse=float(np.mean(y*y)),
                informative=int(np.sum(y!=0)),sign_correct=int(np.sum(p*y>0)))


def pilot(cfg,forecast,weights,job):
    i,seed,focal=job
    s=Simulation(seed,core.seats_for(cfg,seed,focal,standard.ORDERS[i%6],bool((i//6+focal)%2)),
                 resource_observers=True)
    g=s.game;n=0;counts={str(k):0 for k in GAINS}
    for _ in range(20000):
        if g.winner is not None:return [seed,focal,n,counts]
        b,v=s.decision();locked=bool(getattr(b,"cert_queue",()));a=b.choose(v)
        if v.seat==focal and a.kind=="robber" and (m:=menu(b,v,a,locked=locked)):
            n+=1
            for gain in GAINS:
                j,k=[evaluate(b,v,m,forecast=forecast,w=w,gain=gain) for w in weights]
                g.validate(j);g.validate(k)
                counts[str(gain)]+=j!=k
        s.advance(a)
    raise RuntimeError("Unfinished pilot")


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7);a=p.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes()
    assert sha256(raw).hexdigest()==PIN
    cfg=json.loads(raw)
    cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_bytes())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    fp=Path("experiments/challengers/200/challenger-200-build-horizon.json").read_bytes()
    forecast=json.loads(fp)["weights"][0]
    meta=dict(experiment=201,objective=__doc__,incumbent=CONTROL,incumbent_config_sha256=PIN,
        graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        docs_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        samples=SAMPLES,panels=PANELS,gains=GAINS,tapes=TAPES,horizon=HORIZON,
        forecast_file_sha256=sha256(fp).hexdigest(),forecast=forecast,features_full=LONG,features_short=SHORT,
        design="Sample one ordinary menu uniformly per focal game, alternative uniformly among close exact legal target/victim choices. Branch paired IID dice two times only to 8 turns; label difference in paid city/settlement count minus visible-score-weighted opposing builds. Match a nested control with scalar builder propensity and generic blockade, against resource-specific deficit/posterior features. This approximates a local rollout contrast, not a terminal value model. Held rich MSE must beat zero and nested controls by .001 in both regimes.")
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_bytes()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision"):return
    save(a.output,r)
    def arm(w,g):
        return dict(cfg,architecture=ARCH,recipe_denial=dict(weights=w,gain=g,forecast=forecast))
    def jobs(k,n=0):
        start,b=SAMPLES[k]
        return [(i,start+i,f) for i in range(b) for f in range(4)][n:]
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(a.pages/"runtime"),cfg,graph)) as pool:
        for k in ("fit_labels","held_labels"):
            rr=r.setdefault(k+"_raw",[])
            for x in pool.map(partial(collect,cfg,forecast),jobs(k,len(rr)),chunksize=2):
                rr.append(x)
                if len(rr)%32==0:save(a.output,r)
            save(a.output,r);print(k,len(rr),sum("x" in x for x in rr),flush=True)
        weights=[learn(r["fit_labels_raw"],len(w)) for w in (LONG,SHORT)]
        r["weights"]=weights
        hold={k:{tag:quality([x for x in r["held_labels_raw"] if x["strict"]==z],w)
                 for tag,w in zip(("full","short"),weights)}
               for k,z in (("mixed",False),("strict",True))}
        r.update(held_quality=hold,candidate=None,diagnostic_candidate=arm(weights[0],16.))
        print("held",hold,flush=True)
        if not all(min(x["full"]["null_mse"],x["short"]["mse"])-x["full"]["mse"]>=.001 for x in hold.values()):
            r["decision"]="reject: held action-effect gate";save(a.output,r);return
        if "pilot_raw" not in r:
            r["pilot_raw"]=list(pool.map(partial(pilot,cfg,forecast,weights),jobs("pilot"),chunksize=2))
        counts={str(g):sum(row[3][str(g)]>0 for row in r["pilot_raw"]) for g in GAINS}
        r["pilot_contrast"]=counts
        keep=[g for g in GAINS if counts[str(g)]>=12]
        print("pilot",counts,flush=True)
        if not keep:
            r["decision"]="reject: insufficient decision reach";save(a.output,r);return
        def run(k,arms):
            start,n,mode=PANELS[k];key=k+"_raw"
            if key not in r:
                r[key]=core.run(pool,arms,start,n,mode,k+"_partial",a.output,r)
            rows=r[key]
            r[k]={tag:scores(z) for tag,z in rows.items()}
            assert not any(q["unfinished"] for q in r[k].values())
            print(k,{tag:q["wins"] for tag,q in r[k].items()},flush=True)
            save(a.output,r)
            return rows
        pop=[("incumbent",cfg)]+[(f"{tag}:{g}",arm(w,g)) for tag,w in zip(("full","short"),weights) for g in keep]
        x,y=[run(k,pop) for k in ("fit_mixed","fit_strict")]
        def gain(g,ctrl):
            k=f"full:{g}"
            return .75*paired(x[k],x[ctrl])["gain"]+.25*paired(y[k],y[ctrl])["gain"]
        rank={g:min(gain(g,"incumbent"),gain(g,f"short:{g}")) for g in keep}
        best=max(keep,key=rank.get)
        cand=arm(weights[0],best);simple=arm(weights[1],best)
        r.update(fit_rank=rank,selected_gain=best,diagnostic_candidate=cand)
        if rank[best]<=0:
            r["decision"]="reject: fit did not beat both controls";save(a.output,r);return
        for k in ("screen","conservative","mirror","strong"):
            rows=run(k,[("candidate",cand),("incumbent",cfg)]+([("control",simple)] if k in ("screen","conservative") else []))
            d=paired(rows["candidate"],rows["incumbent"]);r[k+"_paired"]=d
            if k=="screen":r["screen_ok"]=d["gain"]>=.015
            if k=="conservative" and not r["screen_ok"]:r["decision"]="reject: screen"
            if k=="mirror" and d["ci95"][0]<=-.03:r["decision"]="reject: mirror"
            if k=="strong":
                ok=d["gain"]>=.02 and d["ci95"][0]>0
                r["decision"]="promote" if ok else "reject: strong"
                if ok:r.update(candidate=cand,parameters=cand["parameters"])
            save(a.output,r)
            if r.get("decision"):break


if __name__=="__main__":
    main()
