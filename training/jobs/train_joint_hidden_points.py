"""Validate frozen card-age posterior on actual rival points and train robber ordering."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import log,log1p
from pathlib import Path
from subprocess import check_output
from functools import partial

from fit_dense_value import CONTROL,PIN
from planning_deck_age import PurchaseLedger
from planning_joint_hidden_points import ARCH,policy,marginals,snapshot
from run import Simulation
import train_discard_horizon as core
from train_planning_v2 import paired,save,scores
import validate_strong as standard

DATA=dict(held_mixed=(23047000,60,"strong"),held_strict=(23048000,48,"conservative"))
GAMES=dict(fit_mixed=(23051000,30,"strong"),fit_strict=(23052000,24,"conservative"),
           screen=(23061000,108,"strong"),conservative=(23071000,108,"conservative"),
           mirror=(23081000,256,"mirror"),strong=(23091000,756,"strong"))
DONOR=Path("experiments/challengers/210/challenger-210-deck-age.json")


def init(root,control,graph):
    core.policy=policy
    core.init(root,control,graph)


def gather(control,job):
    mode,i,seed,p=job
    sim=Simulation(seed,core.seats_for(control,seed,p,standard.ORDERS[i%6],mode=="conservative"),
                   resource_observers=True)
    g=sim.game;led=PurchaseLedger();rows=[];seen=set()
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision();a=b.choose(v)
        if v.seat==p and v.phase=="robber" and v.turn not in seen and max(v.scores)<10:
            seen.add(v.turn)
            z=snapshot(led,v)
            assert z is not None
            if any(6<=v.scores[q]<=8 and z[2][q] for q in range(4) if q!=p):
                labels=tuple(sum(card=="point" for card,_ in x.development) for x in g.players)
                rows.append([v.turn,*z,v.scores,labels])
        n=len(g.events)
        sim.advance(a)
        led.observe([e for e in g.events[n:] if e.viewers is None])
    assert g.winner is not None
    return [seed,i%6,p,rows]


def metric(rows,b,s):
    errors=[]
    for _,_,p,data in rows:
        for _,d,k,age,visible,truth in data:
            for q,pr in enumerate(marginals(d,k,tuple(map(tuple,age)),b,s)):
                if p==q or not 6<=visible[q]<=8 or not age[q]:continue
                need=9-visible[q]
                predicted=min(1.-1e-8,max(1e-8,sum(pr[need:])))
                y=int(truth[q]>=need)
                pmf=max(1e-8,pr[truth[q]])
                errors.append((-(y*log(predicted)+(1-y)*log1p(-predicted)),(y-predicted)**2,-log(pmf),y))
    totals=list(map(sum,zip(*errors)))
    return dict(count=len(errors),nll=totals[0]/len(errors),brier=totals[1]/len(errors),
                count_nll=totals[2]/len(errors),positives=int(totals[3]))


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
    meta=dict(experiment=211,objective=__doc__,incumbent=CONTROL,incumbent_config=control,
              incumbent_config_sha256=PIN,graph_sha256=sha(graph),simulator_sha256=sha(Path("simulator.py").read_bytes()),
              pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
              pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
              ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
              calibration_panels=DATA,game_panels=GAMES,donor= str(DONOR),donor_sha256=sha(DONOR.read_bytes()),
              design="Use frozen Ch210 age and uniform-hidden coefficients with joint weighted assignment over deck and all rival slots. Validate actual rival hidden VP count and at least nine true VP only once per focal robber turn when rivals sit at 6–8 public VP and own unseen cards. Distinct fresh boards; strong ordinary and conservative regimes. Lower held near-finish log loss vs both controls in both regimes and >=.001 mean edge; then test real robber behavior, not purchases.")
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else meta.copy()
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision"):return
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),control,graph)) as pool:
        for k,(seed,n,mode) in DATA.items():
            key=k+"_labels"
            if key in r:continue
            jobs=[(mode,i,seed+i,f) for i in range(n) for f in range(4)]
            r[key]=list(pool.map(partial(gather,control),jobs,chunksize=2))
            save(a.output,r);print(k,sum(len(z[-1]) for z in r[key]),flush=True)
        models=json.loads(DONOR.read_text())["calibration_models"]
        metrics={k:{l:metric(r[k+"_labels"],*x) for l,x in models.items()} for k in DATA}
        edges=[min(row["exchangeable"]["nll"],row["uniform_hidden"]["nll"])-row["age"]["nll"]
               for k,row in metrics.items() if k.startswith("held")]
        b,s=models["age"]
        diagnostic={**control,"architecture":ARCH,"joint_hidden_points":{"intercept":b,"slope":s,"gain":4.}}
        r.update(calibration_models=models,calibration=metrics,held_edges=edges,diagnostic_candidate=diagnostic,candidate=None)
        save(a.output,r)
        print(metrics,edges,flush=True)
        if min(edges)<=0 or sum(edges)/len(edges)<.001:
            r["decision"]="reject: frozen public ages did not improve both held near-finish panels";save(a.output,r);return
        b0,s0=models["uniform_hidden"]
        flat={**diagnostic,"joint_hidden_points":{"intercept":b0,"slope":s0,"gain":4.}}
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
            r["decision"]="reject: hidden leader policy did not beat both fit controls";save(a.output,r);return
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
