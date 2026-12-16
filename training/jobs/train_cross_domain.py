"""Optimize weighted decisions against mixed, conservative, and mirror opponents.

Selection sees fit panels only. Official promotion panels are fresh, run once,
and all retain the exact incumbent winning plan and legal-action boundaries.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import exp,log,sqrt
from pathlib import Path
from random import Random
from subprocess import check_output
from time import perf_counter

from planning_v2 import parameters
from train_discard_horizon import init,run,describe
from planning_snake import read_snake
from planning_cards import read_cards
from planning_monopoly import read_monopoly
from planning_trade_premium import read_premium
from train_planning_v2 import paired,save,scores

FITTING_SEED=940319
BOUNDS=.48
ELITES=4
WIN_WEIGHTS={"mixed":.55,"strict":.20,"mirror":.25}
# Each factor changes a mutually supporting bundle instead of a global knob,
# making it possible to learn interactions between setup, construction and trades.
AXES=(
    ("network",{"parameters.road_value":1.,"parameters.road_reserve":.8,"parameters.road_award":.8,
                "snake.road":.8,"snake.synergy":.46}),
    ("city_income",{"parameters.production":.8,"parameters.city_resources":1.,"parameters.diversity":-.35,
                    "snake.city":.7,"snake.forecast":.64}),
    ("accessible_economy",{"parameters.diversity":.8,"snake.port":1.,"parameters.trade":.58,
                            "trade_premium.scarcity":.72,"trade_premium.minimum":-.57}),
    ("threat_pricing",{"parameters.trade_rival":.9,"trade_premium.protection":1.,
                       "trade_premium.premium":.78,"trade_premium.minimum":.6,"monopoly.denial":.55}),
    ("development",{"parameters.buy_value":1.,"parameters.army":.8,"cards.plenty":.65,
                    "monopoly.conversion":.73,"monopoly.patience":-.5}),
    ("tempo",{"parameters.road_reserve":-.45,"parameters.buy_value":.46,"parameters.robber":.78,
              "trade_premium.opening":.9,"monopoly.surplus":.55,"cards.plenty":-.6}),
)
READERS={"parameters":parameters,"snake":read_snake,"cards":read_cards,
         "monopoly":read_monopoly,"trade_premium":read_premium}
FIELDS=tuple(sorted({k for _,ax in AXES for k in ax}))

def config(control,z):
    tuned={g:{**control[g]} for g in READERS}
    for f in FIELDS:
        group,key=f.split(".")
        change=max(-BOUNDS,min(BOUNDS,sum(p*ax.get(f,0.) for p,(_,ax) in zip(z,AXES))))
        tuned[group][key]=round(control[group][key]*exp(change),7)
    for group,read in READERS.items():read(tuned[group])
    return {**control,**tuned}

def delta(cfg,control):
    return {f:log(cfg[g][k]/control[g][k]) for f in FIELDS for g,k in [f.split(".")]}

def initial(control):
    pop=[]
    for i,(label,_) in enumerate(AXES):
        for q in (-1,1):
            vec=[0.]*len(AXES);vec[i]=q*.29
            pop.append((f"{label}{q:+d}",config(control,vec)))
    return pop

def resample(g,control,ordered,fitness):
    import numpy as np
    matrix=np.asarray([[ax.get(f,0.) for _,ax in AXES] for f in FIELDS])
    elites=[(n,c) for n,c in ordered if fitness[n]["eligible"]][:ELITES] or ordered[:ELITES]
    zs=[np.linalg.lstsq(matrix,np.asarray(list(delta(c,control).values())),rcond=None)[0] for n,c in elites]
    coeff=np.asarray([4.,3.,2.,1.][:len(zs)])
    center=np.average(zs,axis=0,weights=coeff) * .86
    # Estimate correlated changes rather than mutating all factors independently.
    cov=((np.asarray(zs)-center).T*coeff)@(np.asarray(zs)-center)/coeff.sum()
    vals,basis=np.linalg.eigh(.7*cov+(.11 if g==1 else .078)**2*np.eye(len(center)))
    root=(basis*np.sqrt(np.maximum(vals,0)))@basis.T
    rng=Random(FITTING_SEED+g)
    result=list(ordered[:2])
    result.append((f"g{g+1}-center",config(control,center)))
    for j in range(3 if g==1 else 2):
        eps=root@np.asarray([rng.gauss(0,1) for _ in AXES])
        for sign in (-1,1):
            result.append((f"g{g+1}-{j}-{sign:+d}",config(control,center+sign*eps)))
    return result,{"axis_center":center.tolist(),"covariance":cov.tolist(),"elite":[n for n,c in elites]}

def compare(pop,panels,control):
    res={}
    for name,cfg in pop:
        metrics={r:paired(rows[name],rows["incumbent"]) for r,rows in panels.items()}
        gains={r:p["gain"] for r,p in metrics.items()}
        rms=sqrt(sum(x*x for x in delta(cfg,control).values())/len(FIELDS))
        minimum=min(gains.values())
        score=sum(WIN_WEIGHTS[r]*g for r,g in gains.items())+.4*min(0.,minimum)-.007*rms
        eligible=minimum>=-.105 and not any(scores(rows[n])["unfinished"]
                    for rows in panels.values() for n in (name,"incumbent"))
        res[name]={**metrics,"fitness":score,"eligible":eligible,"rms_log_change":rms}
    return res


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    start=perf_counter()
    catalog={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    ident="planning-robust-evolution-70"
    cfgpath=a.pages/catalog[ident]["path"]
    incumbent=json.loads(cfgpath.read_text())
    assert incumbent["architecture"]=="planning-winning-offer-v1"
    assert sha256(cfgpath.read_bytes()).hexdigest()=="be57a94d82ebab00aa8c2f4fb9cb51b610ec8737d13ad8601e1ebede90aee13d"
    graph=(a.pages/catalog["graph-imitation"]["path"]).read_bytes()
    regimes=("mixed","strict","mirror")
    schedule=((11511000,11514000,11517000),(11512000,11515000,11518000),(11513000,11516000,11519000))
    modes=("strong","conservative","mirror")
    panels={f"fit{g+1}_{r}":(schedule[g][i]+(500000 if a.smoke else 0),
                       6 if a.smoke else (16,24,32)[g],modes[i])
            for g in range(3) for i,r in enumerate(regimes)}
    for name,seed,count,mode in (("screen",11521000,108,"strong"),
       ("conservative",11531000,108,"conservative"),("mirror",11541000,256,"mirror"),
       ("strong",11551000,756,"strong")):
        panels[name]=(seed+(500000 if a.smoke else 0),6 if a.smoke else count,mode)
    reserved=[set(range(s,s+n)) for s,n,_ in panels.values()]
    assert len(set.union(*reserved))==sum(map(len,reserved))
    panel_meta={k:{"seed":v[0],"boards":v[1],"mode":v[2]} for k,v in panels.items()}
    meta={"experiment":"three-generation correlated search over six cross-domain strategy factors with robust fitting",
          "incumbent":ident,"incumbent_architecture":incumbent["architecture"],"incumbent_config":incumbent,
          "incumbent_config_sha256":sha256(cfgpath.read_bytes()).hexdigest(),
          "simulator_sha256":sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
          "graph_sha256":sha256(graph).hexdigest(),
          "pages_tree":check_output(["git","-C",str(a.pages),"rev-parse","HEAD:docs"],text=True).strip(),
          "pages_revision":check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip(),
          "ruleset":"classic-knight-preroll-v1","strong_opponents":[ident,"graph-imitation","planning"],
          "rules":{"panels":panel_meta,"optimizer_seed":FITTING_SEED,"axes":dict(AXES),
                   "max_abs_log_change":BOUNDS,"elite_count":ELITES,"generation_populations":[12,9,7],
                   "focal_seats":4,"opponent_order":"board offset modulo 6",
                   "normal_dice_on_all_panels":True,"fit_regime_minimum_gain":-.105,
                   "fitting_win_weights":WIN_WEIGHTS,"fitting_worst_regime_penalty":.4,"fitting_rms_penalty":.007,
                   "strict_opponents":"reject or cancel giving away a net card",
                   "screen_minimum_gain":.015,"primary_minimum_gain":.02,"primary_lower_ci_minimum":0,
                   "mirror_lower_ci_minimum":-.03},
          "smoke":a.smoke}
    report=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    if any(report.get(k)!=v for k,v in meta.items()):raise RuntimeError("Mismatched experiment inputs")
    if report.get("decision"):
        print(report["decision"]);return
    save(a.output,report)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
         initargs=(str(a.pages/"runtime"),incumbent,graph)) as pool:
        def sample(k,models):
            raw=k+"_boards_raw"
            if raw not in report:
                seed,boards,mode=panels[k]
                panel=run(pool,models,seed,boards,mode,k+"_rows",a.output,report)
                report[raw]=panel
                report[k]={n:scores(rows) for n,rows in panel.items()}
                save(a.output,report)
                print("Finished panel",k,len(models),boards,{n:x["wins"] for n,x in report[k].items()},flush=True)
            return report[raw]
        ref=[("incumbent",incumbent)]
        pop=initial(incumbent)
        report["generations"]=[]
        for g in range(1,4):
            data={r:sample(f"fit{g}_{r}",pop+ref) for r in regimes}
            fitness=compare(pop,data,incumbent)
            order=sorted(pop,key=lambda pair:(fitness[pair[0]]["eligible"],fitness[pair[0]]["fitness"],pair[0]),
                         reverse=True)
            report["generations"].append({"generation":g,"configs":dict(pop),"rank":fitness,
                                          "ordered":[n for n,_ in order]})
            save(a.output,report)
            if g<3:
                pop,distribution=resample(g,incumbent,order,fitness)
                report["generations"][-1]["next_distribution"]=distribution
                save(a.output,report)
        n,candidate=order[0]
        report.update(selected=n,candidate=candidate,parameters=candidate["parameters"],
                      changes={f:{"from":incumbent[g][k],"to":candidate[g][k]} for f in FIELDS
                               for g,k in [f.split(".")] if candidate[g][k]!=incumbent[g][k]})
        save(a.output,report)
        if not fitness[n]["eligible"] and not a.smoke:
            report["decision"]="reject: no finalist satisfied all three fitting floors"
        else:
            screen=sample("screen",[(n,candidate),*ref])
            report["screen_paired"]=paired(screen[n],screen["incumbent"])
            print("Screen",n,report["screen_paired"],flush=True)
            save(a.output,report)
            finalists=[("candidate",candidate),*ref]
            def confirm(k):
                rows=sample(k,finalists)
                seed,boards,_=panels[k]
                report[k]=describe(rows,seed,boards)
                save(a.output,report)
                return report[k]
            confirm("conservative")
            screen_pass=report["screen_paired"]["gain"]>=.015 and not any(x["unfinished"] for x in report["screen"].values())
            if not a.smoke and not screen_pass:
                report["decision"]="reject: cross-domain evolution missed the champion-based screening threshold"
            else:
                mirror=confirm("mirror")
                if not a.smoke and (mirror["paired"]["ci95"][0]<=-.03 or any(x["unfinished"] for x in mirror["summary"].values())):
                    report["decision"]="reject: incumbent mirror guardrail"
                else:
                    strong=confirm("strong")
                    gate=strong["paired"]
                    good=gate["gain"]>=.02 and gate["ci95"][0]>0 and not any(x["unfinished"] for x in strong["summary"].values())
                    report["decision"]="smoke only" if a.smoke else ("promote" if good else "reject: no verified win-rate improvement on strong validation")
    report["wall_seconds_last_invocation"]=round(perf_counter()-start,2)
    save(a.output,report)
    print(report["decision"],flush=True)

if __name__=="__main__":
    main()
