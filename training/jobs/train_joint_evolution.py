"""Defend the deployed finish rules while evolving ordinary decision weights."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import exp,log,sqrt
from pathlib import Path
from random import Random
from subprocess import check_output
from time import perf_counter

# The later optimizer does not alter the shared exact incumbent factory or
# the strict-veto match simulator. These helpers accept any published config.
from train_discard_horizon import init,run,describe
from planning_v2 import parameters
from train_planning_v2 import paired,save,scores

AXES=(("production",{"production":1.,"diversity":-.65,"city_resources":.9}),
      ("routes",{"road_value":1.,"road_reserve":-.85,"road_award":.75}),
      ("development",{"buy_value":1.,"army":1.05}),
      ("trading",{"trade":1.,"trade_rival":-.85,"robber":.35}))
FITTING_SEED=640091
FRONTIER=3


def expansion(center,direction,base,allowance=.47):
    candidate={}
    for k,v in base.items():
        # Limit every regular-policy coefficient to the same relative trust region.
        shift=log(center[k]/v)+direction.get(k,0.)
        candidate[k]=round(v*exp(max(-allowance,min(allowance,shift))),7)
    parameters(candidate)
    return candidate


def revive(incumbent,w):
    assert set(w)==set(incumbent["parameters"])
    return {**incumbent,"parameters":w}


def gen1(incumbent):
    rng=Random(FITTING_SEED)
    base=incumbent["parameters"]
    ans=[]
    for kind,axis in AXES:
        for sign in (-1,1):
            d={k:sign*.255*v for k,v in axis.items()}
            ans.append(("axis-"+kind+("-" if sign<0 else "+"),revive(incumbent,expansion(base,d,base))))
    for n in range(8):
        d={}
        for _,axis in AXES:
            amp=rng.uniform(.11,.34)*rng.choice((-1,1))
            d.update({k:amp*v+rng.uniform(-.10,.10) for k,v in axis.items()})
        ans.append((f"joint-{n:02}",revive(incumbent,expansion(base,d,base))))
    return ans


def gen2(incumbent,frontier,keep_axis):
    rng=Random(FITTING_SEED+1)
    base=incumbent["parameters"]
    models=list(frontier)
    if keep_axis[0] not in {n for n,_ in models}:models.append(keep_axis)
    for node,(name,cfg) in enumerate(frontier):
        w=cfg["parameters"]
        for amp in (-1,1):
            d={k:amp*rng.uniform(.035,.14)*rng.choice((-1,1)) for k in base}
            models.append((f"refine-{node}-{amp:+d}",revive(incumbent,expansion(w,d,base))))
    # A geometric crossover under the same learned family.
    wa,wb=[cfg["parameters"] for _,cfg in frontier[:2]]
    middle={k:round(sqrt(wa[k]*wb[k]),7) for k in base}
    models.append(("joint-crossover",revive(incumbent,middle)))
    return models


def distance(cfg,incumbent):
    return sum(abs(log(v/incumbent["parameters"][k])) for k,v in cfg["parameters"].items())


def compare(finalists,panels,incumbent):
    mixed,strict=panels
    res={}
    for name,cfg in finalists:
        ordinary=paired(mixed[name],mixed["incumbent"])
        safe=paired(strict[name],strict["incumbent"])
        spread=distance(cfg,incumbent)
        viable=(safe["gain"]>=-.035 and not any(scores(r)["unfinished"] for r in (mixed[name],strict[name])))
        # Use paired actual wins, with conservative floor and a mild L1 trust penalty.
        fitness=.72*ordinary["gain"]+.28*safe["gain"]-.0012*spread
        res[name]={"mixed":ordinary,"strict":safe,"distance":spread,"fitness":fitness,"eligible":viable}
    return res


def ordered(rows,comparison):
    return sorted(rows,key=lambda p:(comparison[p[0]]["eligible"],comparison[p[0]]["fitness"],p[0]),reverse=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    start=perf_counter()
    catalog={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    ident="planning-winning-offer-55"
    cfgpath=a.pages/catalog[ident]["path"]
    incumbent=json.loads(cfgpath.read_text())
    assert incumbent["architecture"]=="planning-winning-offer-v1"
    graph=(a.pages/catalog["graph-imitation"]["path"]).read_bytes()
    base=8975000 if a.smoke else 8371000
    panels={"fit1_mixed":(base,6 if a.smoke else 24,"strong"),
            "fit1_strict":(base+3000,6 if a.smoke else 24,"conservative"),
            "fit2_mixed":(base+1000,6 if a.smoke else 48,"strong"),
            "fit2_strict":(base+4000,6 if a.smoke else 36,"conservative"),
            "screen":(base+10000,6 if a.smoke else 108,"strong"),
            "conservative":(base+6000,6 if a.smoke else 108,"conservative"),
            "mirror":(base+30000,6 if a.smoke else 256,"mirror"),
            "strong":(base+20000,6 if a.smoke else 756,"strong")}
    panel_meta={k:{"seed":v[0],"boards":v[1],"mode":v[2]} for k,v in panels.items()}
    meta={"experiment":"two-generation seeded joint ordinary-policy evolution",
          "incumbent":ident,"incumbent_architecture":incumbent["architecture"],"incumbent_config":incumbent,
          "incumbent_config_sha256":sha256(cfgpath.read_bytes()).hexdigest(),
          "simulator_sha256":sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
          "graph_sha256":sha256(graph).hexdigest(),
          "pages_revision":check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip(),
          "ruleset":"classic-knight-preroll-v1","strong_opponents":[ident,"graph-imitation","planning"],
          "rules":{"panels":panel_meta,"optimizer_seed":FITTING_SEED,"axes":dict(AXES),
                   "focal_seats":4,"opponent_order":"board offset modulo 6",
                   "normal_dice_on_all_panels":True,"strict_training_minimum_gain":-.035,
                   "fitting_win_weights":{"mixed":.72,"strict":.28},"fitting_distance_penalty":.0012,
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
        pop=gen1(incumbent)
        ref=[("incumbent",incumbent)]
        report["generation1_configs"]=dict(pop)
        first=[sample(k,pop+ref) for k in ("fit1_mixed","fit1_strict")]
        measure=compare(pop,first,incumbent)
        order=ordered(pop,measure)
        # Preserve one separately evaluated one-axis comparator for optimizer diagnosis.
        best_axis=next(x for x in order if x[0].startswith("axis-"))
        report.update(generation1_rank=measure,frontier=[n for n,_ in order[:FRONTIER]],axis_ablation=best_axis[0])
        after=gen2(incumbent,order[:FRONTIER],best_axis)
        report["generation2_configs"]=dict(after)
        second=[sample(k,after+ref) for k in ("fit2_mixed","fit2_strict")]
        c2=compare(after,second,incumbent)
        report["generation2_rank"]=c2
        n,candidate=ordered(after,c2)[0]
        report.update(selected=n,candidate=candidate,parameters=candidate["parameters"],
                      changes={k:{"from":incumbent["parameters"][k],"to":v} for k,v in candidate["parameters"].items()
                               if v!=incumbent["parameters"][k]})
        save(a.output,report)
        if not c2[n]["eligible"] and not a.smoke:
            report["decision"]="reject: no finalist satisfied the conservative fitting floor"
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
                report["decision"]="reject: joint evolution missed the champion-based screening threshold"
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
