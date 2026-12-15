"""Train and test a calibrated rival scoring-build forecast over the next eight turns."""
import argparse,json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
import numpy as np

from fit_dense_value import CONTROL,PIN
from planning_build_horizon import ARCH,SHORT,LONG,features,menu,policy,select
from run import Simulation
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

LABELS={"forecast_fit":(21947000,54),"forecast_held":(21949000,30),"pilot":(21951000,24)}
PANELS=dict(mixed_fit=(21952000,24,"strong"),strict_fit=(21953000,18,"conservative"),
            screen=(21961000,108,"strong"),conservative=(21971000,108,"conservative"),
            mirror=(21981000,256,"mirror"),strong=(21991000,756,"strong"))
GAINS=(3.,7.,13.)
LAP=8


def init(runtime,cfg,graph):
    core.policy=policy
    core.init(runtime,cfg,graph)


def next_build(turn,when):
    return int(any(turn<=t<turn+LAP for t in when))


def collect(cfg,job):
    i,seed,focal=job
    strict=bool((i//6+focal)%2)
    s=Simulation(seed,core.seats_for(cfg,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    g=s.game
    anchors=[]
    builds=[[] for _ in range(4)]
    for _ in range(20000):
        if g.winner is not None:
            break
        b,v=s.decision()
        locked=bool(getattr(b,"cert_queue",()))
        a=b.choose(v)
        if v.seat==focal and v.phase=="robber" and max(v.scores)<9 and not (
                locked or b.last_winning_quote or b.last_certificate):
            anchors.append((v.turn,[(p,features(b,v,p)) for p in range(4) if p!=focal]))
        if a.kind in ("city","settlement"):
            builds[v.seat].append(v.turn)
        s.advance(a)
    else:
        raise RuntimeError("Unfinished source")
    return [seed,focal,strict,[[t,p,f,next_build(t,builds[p])] for t,people in anchors for p,f in people]]


def learn(rows,n):
    x=np.array([k[:n] for k,_ in rows]);y=np.array([v for _,v in rows],float)
    scale=np.maximum(.12,np.sqrt((x*x).mean(axis=0)));scale[0]=1.
    z=x/scale
    ridge=np.diag([0.]+[.04]*(n-1))
    w=np.zeros(n)
    for _ in range(22):
        p=1/(1+np.exp(-np.clip(z@w,-24,24)))
        q=p*(1-p)
        d=np.linalg.solve((z.T*q)@z/len(y)+ridge,z.T@(y-p)/len(y)-ridge@w)
        w+=d
        if np.linalg.norm(d)<1.e-8:break
    return [round(float(x),8) for x in w/scale]


def metrics(data,w):
    n=len(w)
    x=np.array([k[:n] for k,y in data]);y=np.array([y for k,y in data])
    z=np.clip(x@w,-24,24)
    p=1/(1+np.exp(-z))
    return dict(n=len(y),positive=int(y.sum()),brier=float(np.mean((y-p)**2)),
                nll=float(np.mean(np.logaddexp(0,z)-y*z)),mean_prediction=float(p.mean()))


def pilot(cfg,weights,job):
    i,seed,focal=job
    s=Simulation(seed,core.seats_for(cfg,seed,focal,standard.ORDERS[i%6],bool((i//6+focal)%2)),
                 resource_observers=True)
    g=s.game
    ct={str(g):Counter() for g in GAINS}
    for _ in range(20000):
        if g.winner is not None:
            return [seed,focal,{k:dict(v) for k,v in ct.items()}]
        b,v=s.decision();locked=bool(getattr(b,"cert_queue",()));a=b.choose(v)
        if v.seat==focal and a.kind=="robber":
            x,y=[menu(b,v,a,locked=locked,w=w) for w in weights]
            for gain in GAINS:
                j,k=select(a,x,weight=gain),select(a,y,weight=gain)
                if j!=a:g.validate(j)
                if k!=a:g.validate(k)
                ct[str(gain)][("unchanged" if j==k==a else "shared" if j==k else "different")]+=1
        s.advance(a)
    raise RuntimeError("Unfinished pilot")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes()
    assert sha256(raw).hexdigest()==PIN
    incumbent=json.loads(raw)
    cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_bytes())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    meta=dict(experiment=200,objective=__doc__,incumbent=CONTROL,incumbent_config_sha256=PIN,
              strong_opponents=[CONTROL,"graph-imitation","planning"],
              graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
              docs_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
              ruleset="classic-knight-preroll-v1",labels=LABELS,panels=PANELS,horizon=LAP,
              features_full=LONG,features_control=SHORT,gains=GAINS,
              design="Actual next scoring build under observed continuation, not counterfactual robber effectiveness. Fit regularized sigmoid on public geometry, tracker posterior and game state. Include any paid city or settlement in next 8 turns, inclusive of anchor current turn; if game ends before horizon, no later builds. Compare a nested score/hand/turn control. Calibration must improve Brier by .002 and improve NLL separately on both held regimes, then at least 12 contrasting frozen games. Normal dice on all phases.")
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_bytes()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision"):return
    save(a.output,r)
    def jobs(name,done=0):
        start,n=LABELS[name]
        return [(i,start+i,f) for i in range(n) for f in range(4)][done:]
    def arm(w,g):
        return dict(incumbent,architecture=ARCH,build_horizon=dict(weights=w,gain=g))
    with ProcessPoolExecutor(a.workers,initializer=init,
                             initargs=(str(a.pages/"runtime"),incumbent,graph)) as pool:
        for key in ("forecast_fit","forecast_held"):
            out=r.setdefault(key+"_raw",[])
            for x in pool.map(partial(collect,incumbent),jobs(key,len(out)),chunksize=2):
                out.append(x)
                if len(out)%32==0:save(a.output,r)
            print(key,len(out),sum(len(x[3]) for x in out),flush=True)
            save(a.output,r)
        def flat(key,strict=None):
            return [(x[2],x[3]) for s,f,z,rows in r[key+"_raw"] if strict is None or z==strict for x in rows]
        weights=[learn(flat("forecast_fit"),len(feats)) for feats in (LONG,SHORT)]
        metrics_held={kind:{tag:metrics(flat("forecast_held",strict),w) for tag,w in zip(("full","simple"),weights)}
                      for kind,strict in (("mixed",False),("strict",True))}
        r.update(weights=weights,held_calibration=metrics_held,diagnostic_candidate=arm(weights[0],13.),candidate=None)
        print("calibration",metrics_held,flush=True)
        if not all(x["simple"]["brier"]-x["full"]["brier"]>=.002 and x["full"]["nll"]<x["simple"]["nll"]
                   for x in metrics_held.values()):
            r["decision"]="reject: calibration gate"
            save(a.output,r);return
        if "pilot_raw" not in r:
            r["pilot_raw"]=list(pool.map(partial(pilot,incumbent,weights),jobs("pilot"),chunksize=2))
        freq={str(g):sum(bool(x[str(g)].get("different")) for _,_,x in r["pilot_raw"]) for g in GAINS}
        keep=[g for g in GAINS if freq[str(g)]>=12]
        r["pilot_contrast"]=freq
        print("pilot",freq,flush=True)
        if not keep:
            r["decision"]="reject: insufficient decision reach"
            save(a.output,r);return
        def play(name,arms):
            start,n,mode=PANELS[name]
            k=name+"_raw"
            if k not in r:
                r[k]=core.run(pool,arms,start,n,mode,name+"_partial",a.output,r)
            sums={tag:scores(v) for tag,v in r[k].items()}
            assert not any(x["unfinished"] for x in sums.values())
            r[name]=sums
            print(name,{k:x["wins"] for k,x in sums.items()},flush=True)
            save(a.output,r)
            return r[k]
        pop=[("incumbent",incumbent)]+[(f"{tag}:{g}",arm(w,g)) for tag,w in zip(("full","simple"),weights) for g in keep]
        x,y=[play(k,pop) for k in ("mixed_fit","strict_fit")]
        def score(g,against):
            k=f"full:{g}"
            return .75*paired(x[k],x[against])["gain"]+.25*paired(y[k],y[against])["gain"]
        value={g:min(score(g,"incumbent"),score(g,f"simple:{g}")) for g in keep}
        g=max(keep,key=value.get)
        r.update(fit_objective=value,selected_gain=g,diagnostic_candidate=arm(weights[0],g))
        if value[g]<=0:
            r["decision"]="reject: fit did not beat both controls"
            save(a.output,r);return
        cand,simple=arm(weights[0],g),arm(weights[1],g)
        fin=[("candidate",cand),("incumbent",incumbent)]
        for name in ("screen","conservative","mirror","strong"):
            rr=play(name,fin+([("control",simple)] if name in ("screen","conservative") else []))
            d=paired(rr["candidate"],rr["incumbent"]);r[name+"_paired"]=d
            if name=="screen":
                r["screen_ok"]=d["gain"]>=.015
            if name=="conservative" and not r["screen_ok"]:r["decision"]="reject: screen"
            if name=="mirror" and d["ci95"][0]<=-.03:r["decision"]="reject: mirror"
            if name=="strong":
                good=d["gain"]>=.02 and d["ci95"][0]>0
                r["decision"]="promote" if good else "reject: strong"
                if good:r.update(candidate=cand,parameters=cand["parameters"])
            save(a.output,r)
            if r.get("decision"):break
        print(r.get("decision"),flush=True)


if __name__=="__main__":
    main()
