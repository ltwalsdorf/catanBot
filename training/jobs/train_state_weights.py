"""Optimize weighted decisions against mixed, conservative, and mirror opponents.

Selection sees fit panels only. Official promotion panels are fresh, run once,
and all retain the exact incumbent winning plan and legal-action boundaries.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from random import Random
from subprocess import check_output
from time import perf_counter

from planning_state_weights import ARCH, CONTEXTS, HEADS, LIMIT, coefficients, policy
import train_discard_horizon as core
core.policy=policy
from train_discard_horizon import init,run,describe
from planning_snake import read_snake
from train_planning_v2 import paired,save,scores

FITTING_SEED=820219
WIN_WEIGHTS={"mixed":.51,"strict":.31,"mirror":.18}
COORDS=tuple((i,j) for i in range(len(HEADS)) for j in range(len(CONTEXTS)))


def config(control,d):
    matrix=[[round(max(-LIMIT,min(LIMIT,d.get((i,j),0.))),7) for j in range(len(CONTEXTS))]
            for i in range(len(HEADS))]
    coefficients(matrix)
    return {**control,"architecture":ARCH,"state_weights":matrix}


def delta(cfg):
    return {(i,j):cfg["state_weights"][i][j] for i,j in COORDS}


def initial(control):
    rng=Random(FITTING_SEED)
    templates=(
        {(0,1):-.36,(1,1):.44,(2,1):-.25},
        {(0,2):-.28,(1,2):.47,(2,2):.18},
        {(0,3):-.43,(1,3):.15,(2,3):.38},
    )
    out=[(f"context-{i}-{sign:+d}",config(control,{k:sign*x for k,x in row.items()}))
            for i,row in enumerate(templates) for sign in (-1,1)]
    for i in range(6):
        out.append((f"joint-{i}",config(control,{(h,j):rng.gauss(0,.19 if j==0 else .30)
                                                for h,j in COORDS})))
    return out


def resample(control,ordered):
    rng=Random(FITTING_SEED+1)
    ranks=(4,3,2,1)
    elite=[delta(c) for _,c in ordered[:4]]
    center={k:sum(w*a[k] for w,a in zip(ranks,elite))/sum(ranks) for k in COORDS}
    sig={k:max(.15,min(.40,sqrt(sum(w*(a[k]-center[k])**2 for w,a in zip(ranks,elite))/sum(ranks))))
         for k in COORDS}
    out=list(ordered[:2])+[("fitted-center",config(control,center))]
    for i in range(3):
        d={k:rng.gauss(0,sig[k]) for k in COORDS}
        out.extend((f"resample-{i}-{sign:+d}",config(control,{k:center[k]+sign*d[k] for k in COORDS}))
                   for sign in (-1,1))
    # Fit-only ablations: same intercepts, remove all state effects. Not selectable.
    out.extend(("static-"+n,config(control,{k:x for k,x in delta(c).items() if k[1]==0}))
               for n,c in out[:3])
    return out,{"center":list(center.values()),"sigma":list(sig.values()),"ranks":[n for n,_ in ordered[:4]]}


def compare(pop,panels,control):
    res={}
    for name,cfg in pop:
        metrics={r:paired(rows[name],rows["incumbent"]) for r,rows in panels.items()}
        gains={r:p["gain"] for r,p in metrics.items()}
        rms=sqrt(sum(x*x for x in delta(cfg).values())/len(COORDS))
        score=sum(WIN_WEIGHTS[r]*g for r,g in gains.items())+.35*min(0.,min(gains.values()))-.007*rms
        eligible=(not name.startswith("static-") and min(gains.values())>=-.09 and
                  not any(scores(rows[n])["unfinished"] for rows in panels.values() for n in (name,"incumbent")))
        res[name]={**metrics,"fitness":score,"eligible":eligible,"rms_coefficients":rms}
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
    schedule=((10311000,10313000,10315000),(10316000,10317000,10318000))
    modes=("strong","conservative","mirror")
    panels={f"fit{g+1}_{r}":(schedule[g][i]+(60000000 if a.smoke else 0),
                       6 if a.smoke else (24,42)[g],modes[i])
            for g in range(2) for i,r in enumerate(regimes)}
    for name,seed,count,mode in (("screen",10321000,108,"strong"),
       ("conservative",10331000,108,"conservative"),("mirror",10341000,256,"mirror"),
       ("strong",10351000,756,"strong")):
        panels[name]=(seed+(60000000 if a.smoke else 0),6 if a.smoke else count,mode)
    reserved=[set(range(s,s+n)) for s,n,_ in panels.values()]
    assert len(set.union(*reserved))==sum(map(len,reserved))
    panel_meta={k:{"seed":v[0],"boards":v[1],"mode":v[2]} for k,v in panels.items()}
    meta={"experiment":"evolve independent purchase-weight schedules across public race and production contexts",
          "incumbent":ident,"incumbent_architecture":incumbent["architecture"],"incumbent_config":incumbent,
          "incumbent_config_sha256":sha256(cfgpath.read_bytes()).hexdigest(),
          "simulator_sha256":sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
          "graph_sha256":sha256(graph).hexdigest(),
          "pages_revision":check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip(),
          "ruleset":"classic-knight-preroll-v1","strong_opponents":[ident,"graph-imitation","planning"],
          "rules":{"panels":panel_meta,"optimizer_seed":FITTING_SEED, "contexts":list(CONTEXTS),"heads":list(HEADS),
                   "max_abs_log_change":LIMIT,"elite_count":4,"generation_populations":[12,12],
                   "focal_seats":4,"opponent_order":"board offset modulo 6",
                   "normal_dice_on_all_panels":True,"fit_regime_minimum_gain":-.09,
                   "fitting_win_weights":WIN_WEIGHTS,"fitting_worst_regime_penalty":.35,"fitting_rms_penalty":.007,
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
        for g in range(1,3):
            data={r:sample(f"fit{g}_{r}",pop+ref) for r in regimes}
            fitness=compare(pop,data,incumbent)
            order=sorted(pop,key=lambda pair:(fitness[pair[0]]["eligible"],fitness[pair[0]]["fitness"],pair[0]),
                         reverse=True)
            report["generations"].append({"generation":g,"configs":dict(pop),"rank":fitness,
                                          "ordered":[n for n,_ in order]})
            save(a.output,report)
            if g<2:
                pop,distribution=resample(incumbent,order)
                report["generations"][-1]["next_distribution"]=distribution
                save(a.output,report)
        n,candidate=order[0]
        report.update(selected=n,candidate=candidate,parameters=candidate["parameters"],
                      state_weights=candidate["state_weights"])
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
                report["decision"]="reject: state-varying weights missed the champion-based screening threshold"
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
