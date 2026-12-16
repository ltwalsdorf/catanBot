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
from train_planning_v2 import paired,save,scores

FITTING_SEED=760217
BOUNDS=.66
ELITES=4
WIN_WEIGHTS={"mixed":.52,"strict":.30,"mirror":.18}


AXES=(
    ("resource-diversity",{"snake:synergy":1.,"snake:forecast":.7,"snake:floor":.7,"parameters:diversity":1.}),
    ("city-engine",{"snake:city":1.,"parameters:city_resources":1.2,"parameters:production":.7}),
    ("routes",{"snake:road":1.,"parameters:road_value":1.,"parameters:road_reserve":-.7}),
    ("ports-and-growth",{"snake:port":1.,"parameters:buy_value":-.9,"parameters:army":-.55}),
)
KEYS={k for _,axis in AXES for k in axis}
CEILING={"snake":4,"parameters":8}

def weights(cfg):
    return {k:cfg[k.split(":")[0]][k.split(":")[1]] for k in sorted(KEYS)}

def config(control,d):
    cfg={**control}
    for block in CEILING:
        cfg[block]=dict(control[block])
    for key,value in weights(control).items():
        grp,feature=key.split(":")
        cfg[grp][feature]=round(min(CEILING[grp],value*exp(max(-BOUNDS,min(BOUNDS,d.get(key,0.))))),7)
    parameters(cfg["parameters"])
    read_snake(cfg["snake"])
    return cfg


def delta(cfg,control):
    base=weights(control)
    return {k:log(w/base[k]) for k,w in weights(cfg).items()}


def initial(control):
    rng=Random(FITTING_SEED)
    seeds=[(f"{label}{'+' if sign>0 else '-'}",
            config(control,{k:sign*.37*w for k,w in axes.items()}))
           for label,axes in AXES for sign in (-1,1)]
    for j in range(4):
        seeds.append((f"diffuse-{j}",config(control,{k:rng.gauss(0,.29) for k in sorted(KEYS)})))
    return seeds


def resample(g,control,ordered):
    rng=Random(FITTING_SEED+g)
    elite=[delta(c,control) for _,c in ordered[:ELITES]]
    keys=tuple(sorted(KEYS))
    rank_weights=(4,3,2,1)
    center={k:sum(w*x[k] for w,x in zip(rank_weights,elite))/sum(rank_weights) for k in keys}
    sigma={k:max(.13 if g==1 else .085,min(.38,1.15*sqrt(sum(
        w*(x[k]-center[k])**2 for w,x in zip(rank_weights,elite))/sum(rank_weights)))) for k in keys}
    # Retest two elites on fresh games so deltas do not survive on old lucky boards.
    result=list(ordered[:2])
    result.append((f"g{g+1}-center",config(control,center)))
    # Antithetic candidate pairs estimate both directions equally at each step.
    pair_count=3 if g==1 else 2
    for j in range(pair_count):
        eps={k:rng.gauss(0,sigma[k]) for k in keys}
        for sign in (-1,1):
            result.append((f"g{g+1}-{j}-{sign:+d}",
                          config(control,{k:center[k]+sign*eps[k] for k in keys})))
    if g==1:
        result.append(("g2-outlier",config(control,{k:rng.gauss(0,.32) for k in keys})))
    else:
        # Isolate draft from ordinary economy on the same final fit panels.
        for block in ("snake","parameters"):
            partial={k:x for k,x in center.items() if k.startswith(block+":")}
            result.append((f"g3-{block}-only",config(control,partial)))
    assert len({tuple(weights(c).items()) for _,c in result})==len(result)
    return result,{"log_means":center,"log_sigmas":sigma,"elite":[n for n,_ in ordered[:ELITES]]}


def compare(pop,panels,control):
    res={}
    for name,cfg in pop:
        metrics={r:paired(rows[name],rows["incumbent"]) for r,rows in panels.items()}
        gains={r:p["gain"] for r,p in metrics.items()}
        rms=sqrt(sum(x*x for x in delta(cfg,control).values())/len(KEYS))
        minimum=min(gains.values())
        score=sum(WIN_WEIGHTS[r]*g for r,g in gains.items())+.4*min(0.,minimum)-.007*rms
        eligible=minimum>=-.09 and not any(scores(rows[n])["unfinished"]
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
    graph=(a.pages/catalog["graph-imitation"]["path"]).read_bytes()
    regimes=("mixed","strict","mirror")
    schedule=((9711000,9714000,9717100),(9712000,9715100,9717300),(9713000,9716100,9717500))
    modes=("strong","conservative","mirror")
    panels={f"fit{g+1}_{r}":(schedule[g][i]+(500000 if a.smoke else 0),
                       6 if a.smoke else (18,24,30)[g],modes[i])
            for g in range(3) for i,r in enumerate(regimes)}
    for name,seed,count,mode in (("screen",9721000,108,"strong"),
       ("conservative",9731000,108,"conservative"),("mirror",9741000,256,"mirror"),
       ("strong",9751000,756,"strong")):
        panels[name]=(seed+(500000 if a.smoke else 0),6 if a.smoke else count,mode)
    reserved=[set(range(s,s+n)) for s,n,_ in panels.values()]
    assert len(set.union(*reserved))==sum(map(len,reserved))
    panel_meta={k:{"seed":v[0],"boards":v[1],"mode":v[2]} for k,v in panels.items()}
    meta={"experiment":"joint evolution of setup draft and ordinary growth weights with block ablations",
          "incumbent":ident,"incumbent_architecture":incumbent["architecture"],"incumbent_config":incumbent,
          "incumbent_config_sha256":sha256(cfgpath.read_bytes()).hexdigest(),
          "simulator_sha256":sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
          "graph_sha256":sha256(graph).hexdigest(),
          "pages_revision":check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip(),
          "ruleset":"classic-knight-preroll-v1","strong_opponents":[ident,"graph-imitation","planning"],
          "rules":{"panels":panel_meta,"optimizer_seed":FITTING_SEED,"axes":dict(AXES),
                   "max_abs_log_change":BOUNDS,"elite_count":ELITES,"generation_populations":[12,10,9],
                   "focal_seats":4,"opponent_order":"board offset modulo 6",
                   "normal_dice_on_all_panels":True,"fit_regime_minimum_gain":-.09,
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
                pop,distribution=resample(g,incumbent,order)
                report["generations"][-1]["next_distribution"]=distribution
                save(a.output,report)
        n,candidate=order[0]
        report.update(selected=n,candidate=candidate,parameters=candidate["parameters"],
                      changes={k:{"from":weights(incumbent)[k],"to":v}
                               for k,v in weights(candidate).items() if v!=weights(incumbent)[k]})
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
                report["decision"]="reject: robust evolution missed the champion-based screening threshold"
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
