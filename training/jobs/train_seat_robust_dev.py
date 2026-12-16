"""Fit development card priorities for the same policy across all four seats."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from math import exp
from pathlib import Path
from statistics import mean
from subprocess import check_output

from fit_dense_value import CONTROL,PIN
from planning_winning_offer import parameters,read_cards,read_monopoly
from run import simulate
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

PANELS = dict(mixed=(21847000,24,"strong"), strict=(21849000,24,"conservative"),
              screen=(21861000,108,"strong"), conservative=(21871000,108,"conservative"),
              mirror=(21881000,256,"mirror"), strong=(21891000,756,"strong"))
ACQUIRE={"parameters.buy_value":.24,"parameters.army":.19}
SPEND={"cards.plenty":.38,"monopoly.patience":-.25,"monopoly.early":.24}


def mutate(base,buy,spend):
    if buy not in (-1,0,1) or spend not in (-1,0,1):
        raise ValueError("Unregistered search step")
    c=deepcopy(base)
    for d,axis in ((buy,ACQUIRE),(spend,SPEND)):
        for term,k in axis.items():
            if d:
                group,field=term.split(".")
                c[group][field]=round(c[group][field]*exp(d*k),8)
    parameters(c["parameters"]);read_cards(c["cards"]);read_monopoly(c["monopoly"])
    return c


def play(job):
    name,cfg,seed,order,strict=job
    out=[]
    for f in range(4):
        bots=core.seats_for(cfg,seed,f,standard.ORDERS[order],strict)
        game,_=simulate(seed,bots=bots,resource_observers=True)
        out.append([int(game.winner==f),int(game.winner is None),game.score(f,True)])
    return name,[seed,out]


def selection(rows):
    stats={}
    for arm in rows["mixed"]:
        if arm=="incumbent":
            continue
        shifts={}
        for regime,data in rows.items():
            m,b=data[arm],data["incumbent"]
            assert [x[0] for x in m]==[x[0] for x in b]
            if any(x[1] for r in (*m,*b) for x in r[1]):
                raise ValueError("Unfinished fitting game")
            shifts[regime]=[mean(c[1][f][0]-a[1][f][0] for c,a in zip(m,b)) for f in range(4)]
        blended=[.75*x+.25*y for x,y in zip(shifts["mixed"],shifts["strict"])]
        overall=mean(blended)
        # Partially pool lower-tail seat performance toward the mean.
        # Same weights across seats, no position-indexed runtime strategy.
        lower=mean(sorted(blended)[:2])
        robust=.65*overall+.35*lower
        stats[arm]=dict(seats=shifts,weighted_seats=blended,pooled=overall,seat_robust=robust,
                        eligible=(mean(shifts["strict"])>=-.035 and overall>=.012 and robust>0))
    return stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes()
    assert sha256(raw).hexdigest()==PIN
    base=json.loads(raw)
    cat={m["id"]:m for m in json.loads((a.pages/"bots.json").read_bytes())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    population={"incumbent":base}
    for i in (-1,0,1):
        for j in (-1,0,1):
            if i or j:population[f"acq{i:+}:spend{j:+}"]=mutate(base,i,j)
    meta=dict(experiment=199,objective=__doc__,incumbent=CONTROL,incumbent_config_sha256=PIN,
              ruleset="classic-knight-preroll-v1",panels=PANELS,arms=population,
              axes=dict(acquire=ACQUIRE,spend=SPEND), graph_sha256=sha256(graph).hexdigest(),
              simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
              docs_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
              strong_opponents=[CONTROL,"graph-imitation","planning"],
              design="3x3 ordinary-policy acquisition/spending factorial; retain existing proof and rules. Match identical four focal seats and board/opponent order. Fit on 75% mixed and 25% strict, 35% penalty toward lower-half seat mean. Compare pooled-only selection as no-seat-information control.")
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_bytes()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision"):
        return
    save(a.output,r)
    with ProcessPoolExecutor(a.workers,initializer=core.init,
            initargs=(str(a.pages/"runtime"),base,graph)) as pool:
        def fit(name):
            start,n,mode=PANELS[name]
            out=r.setdefault(name+"_seats",{k:[] for k in population})
            done={k:{x[0] for x in y} for k,y in out.items()}
            jobs=((k,c,start+i,i%6,mode=="conservative") for i in range(n) for k,c in population.items()
                  if start+i not in done[k])
            for j,(k,x) in enumerate(pool.map(play,jobs,chunksize=2),1):
                out[k].append(x)
                if j%32==0:
                    save(a.output,r)
            for data in out.values():
                assert len(data)==n
                data.sort()
                assert [x[0] for x in data]==list(range(start,start+n))
            save(a.output,r)
            print(name,{k:sum(z[0] for _,y in t for z in y) for k,t in out.items()},flush=True)
            return out
        stats=selection({k:fit(k) for k in ("mixed","strict")})
        lead=max(stats,key=lambda k:(stats[k]["eligible"],stats[k]["seat_robust"],k))
        control=max(stats,key=lambda k:(mean(stats[k]["seats"]["strict"])>=-.035,stats[k]["pooled"],k))
        cand=population[lead]
        r.update(fit_ranking=stats,selected=lead,pooled_comparator=control,candidate=None,
                 diagnostic_candidate=cand)
        save(a.output,r)
        if not stats[lead]["eligible"]:
            r["decision"]="reject: no seat-robust fitting improvement"
            save(a.output,r);print(r["decision"],flush=True);return
        for panel in ("screen","conservative","mirror","strong"):
            arms=[("incumbent",base),("candidate",cand)]
            if control!=lead and panel in ("screen","conservative"):
                arms.append(("pooled",population[control]))
            start,n,mode=PANELS[panel]
            raw=panel+"_raw"
            if raw not in r:
                r[raw]=core.run(pool,arms,start,n,mode,panel+"_partial",a.output,r)
            rows=r[raw]
            r[panel]=core.describe({k:rows[k] for k in ("incumbent","candidate")},start,n)
            if "pooled" in rows:
                r[panel]["pooled_comparator"]=scores(rows["pooled"])
                r[panel]["vs_pooled"]=paired(rows["candidate"],rows["pooled"])
            pair=r[panel]["paired"]
            complete=not any(scores(x)["unfinished"] for x in rows.values())
            print(panel,{k:scores(x)["wins"] for k,x in rows.items()},pair,flush=True)
            if panel=="screen":
                r["screen_pass"]=complete and pair["gain"]>=.015
            if panel=="conservative" and not r["screen_pass"]:
                r["decision"]="reject: independent screen"
            if panel=="mirror" and (not complete or pair["ci95"][0]<=-.03):
                r["decision"]="reject: mirror"
            if panel=="strong":
                promote=complete and pair["gain"]>=.02 and pair["ci95"][0]>0
                r["decision"]="promote" if promote else "reject: strong"
                if promote:
                    r.update(candidate=cand,parameters=cand["parameters"])
            save(a.output,r)
            if r.get("decision"):
                print(r["decision"],flush=True);break


if __name__=="__main__":
    main()
