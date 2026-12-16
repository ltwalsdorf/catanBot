"""Calibrate public development-card age on disjoint actual draws before testing policy."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import log,log1p
from pathlib import Path
from subprocess import check_output
from functools import partial

from fit_dense_value import CONTROL,PIN
from planning_deck_age import ARCH,PurchaseLedger,policy,probability
from run import Simulation
import train_discard_horizon as core
from train_planning_v2 import paired,save,scores
import validate_strong as standard

DATA=dict(fit_mixed=(22947000,54,"strong"),fit_strict=(22948000,36,"conservative"),
          held_mixed=(22949000,54,"strong"),held_strict=(22950000,36,"conservative"))
GAMES=dict(fit_mixed=(22951000,24,"strong"),fit_strict=(22952000,18,"conservative"),
           screen=(22961000,108,"strong"),conservative=(22971000,108,"conservative"),
           mirror=(22981000,256,"mirror"),strong=(22991000,756,"strong"))


def init(root,control,graph):
    core.policy=policy
    core.init(root,control,graph)


def gather(control,job):
    mode,i,seed,p=job
    sim=Simulation(seed,core.seats_for(control,seed,p,standard.ORDERS[i%6],mode=="conservative"),
                   resource_observers=True)
    g=sim.game;led=PurchaseLedger();rows=[]
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision();a=b.choose(v)
        if v.seat==p and a.kind=="buy":
            z=led.snapshot(v)
            assert z is not None
            rows.append([v.turn,*z,int(g.deck[-1]=="point")])
        n=len(g.events)
        sim.advance(a)
        led.observe([e for e in g.events[n:] if e.viewers is None])
    assert g.winner is not None
    return [seed,i%6,p,rows]


def metric(rows,b,s):
    out=[]
    for _,_,_,draws in rows:
        for _,d,k,age,y in draws:
            p=min(1.-1e-8,max(1e-8,probability(d,k,age,b,s)))
            out.append((-(y*log(p)+(1-y)*log1p(-p)),(y-p)**2,p,y))
    cols=list(map(sum,zip(*out)))
    return dict(count=len(out),nll=cols[0]/len(out),brier=cols[1]/len(out),
                predicted=cols[2]/len(out),actual=cols[3]/len(out))


def fit(rows,aged):
    grid=[(i/4,j/10) for i in range(-6,7) for j in (range(1,9) if aged else (0,))]
    return min(grid,key=lambda z:metric(rows,*z)["nll"]+.001*(z[0]**2+z[1]**2))


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--pages",required=True,type=Path)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--workers",type=int,default=7);a=ap.parse_args()
    sha=lambda p:sha256(p).hexdigest()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes()
    assert sha(raw)==PIN
    control=json.loads(raw)
    cat={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    meta=dict(experiment=210,objective=__doc__,incumbent=CONTROL,incumbent_config=control,
              incumbent_config_sha256=PIN,graph_sha256=sha(graph),simulator_sha256=sha(Path("simulator.py").read_bytes()),
              pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
              pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
              ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
              calibration_panels=DATA,game_panels=GAMES,
              design="Use every actual focal purchase, label next point from simulator after purchase is selected, observe public buy/play events only for features, FIFO approximate retirement of oldest eligible unknown purchases, age clipped at five laps. Compare joint weighted placement of remaining point cards to exchangeable known-count and fitted hidden-slot-uniform models. Need lower held NLL than both controls separately in both regimes and at least .001 pooled improvement over best control before trying policy.")
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else meta.copy()
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision"):return
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),control,graph)) as pool:
        for k,(seed,n,mode) in DATA.items():
            key=k+"_draws"
            if key in r:continue
            jobs=[(mode,i,seed+i,f) for i in range(n) for f in range(4)]
            r[key]=list(pool.map(partial(gather,control),jobs,chunksize=2))
            save(a.output,r);print(k,sum(len(z[-1]) for z in r[key]),flush=True)
        train=r["fit_mixed_draws"]+r["fit_strict_draws"]
        models={"exchangeable":(0.,0.),"uniform_hidden":fit(train,False),"age":fit(train,True)}
        metrics={k:{l:metric(r[k+"_draws"],*x) for l,x in models.items()} for k in DATA}
        edges=[min(row["exchangeable"]["nll"],row["uniform_hidden"]["nll"])-row["age"]["nll"]
               for k,row in metrics.items() if k.startswith("held")]
        b,s=models["age"]
        diagnostic={**control,"architecture":ARCH,"deck_age":{"intercept":b,"slope":s,"gain":8.}}
        r.update(calibration_models=models,calibration=metrics,held_edges=edges,diagnostic_candidate=diagnostic,candidate=None)
        print(metrics,edges,flush=True)
        if min(edges)<=0 or sum(edges)/len(edges)<.001:
            r["decision"]="reject: public ages did not improve both held draw panels";save(a.output,r);return
        b0,s0=models["uniform_hidden"]
        flat={**diagnostic,"deck_age":{"intercept":b0,"slope":s0,"gain":8.}}
        def sample(panel,arms):
            seed,n,mode=GAMES[panel];key="games_"+panel+"_raw"
            if key not in r:
                r[key]=core.run(pool,list(arms.items()),seed,n,mode,key+"_partial",a.output,r)
                r["games_"+panel]={k:scores(v) for k,v in r[key].items()}
                save(a.output,r)
            print(panel,r["games_"+panel],flush=True)
            return r[key]
        arms={"aged":diagnostic,"flat":flat,"incumbent":control}
        xm=sample("fit_mixed",arms);xs=sample("fit_strict",arms)
        gs={k:.75*paired(xm["aged"],xm[k])["gain"]+.25*paired(xs["aged"],xs[k])["gain"]
            for k in ("incumbent","flat")}
        r["policy_fit_gains"]=gs
        if (min(gs.values())<=0 or any(z[3] for p in (xm,xs) for rows in p.values() for z in rows)):
            r["decision"]="reject: aged policy did not beat both fit controls";save(a.output,r);return
        for name in ("screen","conservative","mirror","strong"):
            rows=sample(name,{"candidate":diagnostic,"incumbent":control})
            seed,n,_=GAMES[name]
            r[name]=z=core.describe(rows,seed,n)
            d=z["paired"];unfinished=any(x["unfinished"] for x in z["summary"].values())
            if name=="screen":r["screen_failed"]=unfinished or d["gain"]<.015
            if name=="conservative" and r["screen_failed"]:r["decision"]="reject: independent screen"
            if name=="mirror" and (unfinished or d["ci95"][0]<=-.03):r["decision"]="reject: mirror"
            if name=="strong":
                r["decision"]="promote" if not unfinished and d["gain"]>=.02 and d["ci95"][0]>0 else "reject: strong"
                if r["decision"]=="promote":r.update(candidate=diagnostic,parameters=diagnostic["parameters"])
            save(a.output,r)
            if r.get("decision"):break


if __name__=="__main__":main()
