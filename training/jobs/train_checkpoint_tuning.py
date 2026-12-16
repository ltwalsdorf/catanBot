"""Tune inherited Defense 36 coefficients, keeping its runtime and veto fixed."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import argparse
import json
import subprocess
from time import perf_counter

from planning_trade_defense import policy
from train_trade_leader import describe,init,run
from train_planning_v2 import paired,save,scores

# Multipliers on the exact released policy. These named groups tune correlated
# strategic decisions instead of relying on the noise of individual genes.
FAMILIES={
    "draft-balanced":{"parameters":{"production":.97,"diversity":1.35,"city_resources":.9},
                      "snake":{"forecast":1.25,"synergy":1.7,"city":.82,"port":1.3}},
    "draft-city":{"parameters":{"diversity":.87,"city_resources":1.8},
                  "snake":{"forecast":1.2,"synergy":.88,"city":1.38}},
    "draft-port":{"parameters":{"diversity":.9},"snake":{"port":3.3,"forecast":1.18,"city":.86}},
    "draft-expansion":{"parameters":{"city_resources":.55,"road_value":1.34},
                       "snake":{"synergy":1.28,"road":4.7,"city":.66,"port":1.5}},
    "roads-eager":{"parameters":{"road_value":1.55,"road_reserve":.65,"road_award":1.55}},
    "roads-selective":{"parameters":{"road_value":.72,"road_reserve":1.55,"road_award":1.85}},
    "development":{"parameters":{"buy_value":1.52,"army":1.44,"road_value":.78},
                   "snake":{"city":1.18,"road":.7}},
    "infrastructure":{"parameters":{"buy_value":.62,"army":.82,"road_value":1.2,
                                     "road_reserve":1.55,"city_resources":1.8}},
    "deny-leader":{"parameters":{"robber":1.8,"trade_rival":2.1,"army":1.3},
                   "counteroffer":{"risk":1.8},"trade_premium":{"protection":1.45}},
    "market-instinct":{"parameters":{"trade":1.36,"trade_rival":1.2},
                       "counteroffer":{"counter":1.2,"risk":1.27},
                       "trade_premium":{"opening":1.24,"premium":1.6,"minimum":.9}},
    "market-selective":{"parameters":{"trade":.84,"trade_rival":1.2},
                         "counteroffer":{"counter":.85,"risk":1.32},
                         "trade_premium":{"opening":.75,"premium":1.9,"minimum":1.23,"scarcity":1.4}},
    "market-cheaper":{"parameters":{"trade":1.24},"trade_premium":{"opening":.79,"premium":.7,
                        "minimum":.81,"scarcity":.95},"counteroffer":{"risk":.89}},
    "city-and-market":{"parameters":{"city_resources":1.55,"buy_value":1.12,"trade":1.21,
                                      "road_value":.86},
                       "snake":{"city":1.34,"port":1.85},"trade_premium":{"opening":1.15,"premium":1.4}},
    "roads-and-market":{"parameters":{"trade":1.16,"road_value":1.27,"road_award":1.35,"buy_value":.79},
                        "snake":{"road":4.2,"port":2.1,"city":.86},
                        "trade_premium":{"premium":1.55,"protection":1.15}},
    "port-and-development":{"parameters":{"buy_value":1.36,"army":1.2,"trade":1.17},
                            "snake":{"port":3.2,"city":1.12,"synergy":1.1}},
    "balanced-market":{"parameters":{"buy_value":.87,"army":1.17,"road_value":1.18,"trade":1.21},
                        "snake":{"synergy":1.5,"port":1.9,"city":1.12},
                        "trade_premium":{"premium":1.55,"protection":1.2}},
}
LIMITS={"parameters":8,"snake":4,"counteroffer":6,"trade_premium":5}


def variants(incumbent):
    result=[]
    for name,recipe in FAMILIES.items():
        for scale in ((.55,1.) if name in ("draft-city","roads-eager","development","market-instinct","market-selective","balanced-market") else (1.,)):
            model=deepcopy(incumbent)
            model.pop("experiment",None)
            for group,weights in recipe.items():
                for key,mul in weights.items():
                    model[group][key]=round(min(LIMITS[group],max(0.,incumbent[group][key]*(1+scale*(mul-1)))),8)
            if model["trade_defense"]!=incumbent["trade_defense"]:
                raise ValueError("Do not retune the protected trade veto")
            policy(1,0,model)
            result.append((name if scale==1 else name+"-mild",model))
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=5971000)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--train-boards",type=int,default=18)
    p.add_argument("--race-boards",type=int,default=36)
    p.add_argument("--screen-boards",type=int,default=108)
    p.add_argument("--mirror-boards",type=int,default=256)
    p.add_argument("--strong-boards",type=int,default=756)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if not a.smoke and (a.seed!=5971000 or a.screen_boards!=108 or a.mirror_boards<256 or a.strong_boards<756):
        p.error("Use reserved disjoint qualification panels")
    if max(a.train_boards,a.race_boards)>=900 or max(a.strong_boards,a.mirror_boards)>=10000:
        p.error("Panel seed overlap")
    start=perf_counter()
    byid={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    ident="planning-trade-defense-36"
    current=json.loads((a.pages/byid[ident]["path"]).read_text())
    if current["architecture"]!="planning-trade-defense-v1":
        raise ValueError("Use the exact current champion")
    graph=(a.pages/byid["graph-imitation"]["path"]).read_bytes()
    revision=subprocess.check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip()
    panels={"train_mixed":(0,a.train_boards,"strong"),"train_strict":(3000,a.train_boards,"conservative"),
            "race_mixed":(1000,a.race_boards,"strong"),"race_strict":(4000,a.race_boards,"conservative"),
            "screen":(10000,a.screen_boards,"strong"),"primary":(20000,a.strong_boards,"strong"),
            "mirror":(30000,a.mirror_boards,"mirror"),"conservative":(6000,8 if a.smoke else 108,"conservative")}
    configs=variants(current)
    if a.smoke:
        configs=configs[:4]
    meta={"experiment":"retune full Trade Defense checkpoint to stronger opponents",
          "ruleset":"classic-knight-preroll-v1",
          "simulator_sha256":sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
          "incumbent":ident,"incumbent_architecture":current["architecture"],"incumbent_config":current,
          "pages_revision":revision,"graph_sha256":sha256(graph).hexdigest(),
          "strong_opponents":[ident,"graph-imitation","planning"],"smoke":a.smoke,
          "rules":{"panels":{k:[a.seed+v[0],*v[1:]] for k,v in panels.items()},"focal_seats":4,
                   "opponent_order":"board offset modulo 6","fitness":[.72,.28],
                   "screen_minimum_gain":.015,"primary_minimum_gain":.02,"primary_lower_ci_minimum":0,
                   "mirror_lower_ci_minimum":-.03,"dice":"normal in every game"},"tested_configs":dict(configs)}
    if a.output.exists():
        report=json.loads(a.output.read_text())
        if any(report.get(k)!=v for k,v in meta.items()):raise ValueError("Input changed; do not reuse report")
        if report.get("decision"):
            print(report["decision"]);return
    else:
        report=dict(meta)
        save(a.output,report)
    control=("incumbent",current)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
                            initargs=(str(a.pages/"runtime"),current,graph)) as pool:
        def run_panel(label,models):
            offset,boards,mode=panels[label]
            return run(pool,models,a.seed+offset,boards,mode,label+"_rows",a.output,report)

        def fit_panel(label,models):
            key=label+"_boards_raw"
            if key not in report:
                report[key]=run_panel(label,models+[control])
                report[label]={n:scores(v) for n,v in report[key].items()}
                save(a.output,report)
                print(label,"completed",flush=True)
            return report[key]

        def ranking(mixed,strict,n):
            def delta(panel):
                return paired(panel[n],panel["incumbent"])["gain"]
            return .72*delta(mixed)+.28*delta(strict),min(delta(mixed),delta(strict)), scores(mixed[n])["mean_vp"]

        mixed=fit_panel("train_mixed",configs)
        strict=fit_panel("train_strict",configs)
        short=sorted(configs,key=lambda nc:ranking(mixed,strict,nc[0]),reverse=True)[:6]
        race_mixed=fit_panel("race_mixed",short)
        race_strict=fit_panel("race_strict",short)
        finalists=sorted(short,key=lambda nc:ranking(race_mixed,race_strict,nc[0]),reverse=True)[:3]
        report["race_shortlist"]=[n for n,_ in short]
        report["screen_shortlist"]=[n for n,_ in finalists]
        if "screen" not in report:
            s=run_panel("screen",finalists+[control])
            n,c=max(finalists,key=lambda nc:(scores(s[nc[0]])["rate"],scores(s[nc[0]])["mean_vp"]))
            report.update(selected=n,candidate=c,parameters=c["parameters"],
                          screen={name:scores(x) for name,x in s.items()},
                          screen_paired=paired(s[n],s["incumbent"]),screen_boards_raw=s)
            print("Screen",n,report["screen_paired"],flush=True)
            save(a.output,report)
        models=[("candidate",report["candidate"]),control]
        def comparison(label,key=None):
            key=key or label
            if key not in report:
                offset,boards,_=panels[label]
                report[key]=describe(run_panel(label,models),a.seed+offset,boards)
                print(key,report[key]["paired"],flush=True)
                save(a.output,report)
            return report[key]
        comparison("conservative")
        if not a.smoke and (report["screen_paired"]["gain"]<.015 or any(x["unfinished"] for x in report["screen"].values())):
            report["decision"]="reject: checkpoint tuning missed champion screening"
        else:
            mirror=comparison("mirror")
            if not a.smoke and (mirror["paired"]["ci95"][0]<=-.03 or any(x["unfinished"] for x in mirror["summary"].values())):
                report["decision"]="reject: current champion mirror guardrail"
            else:
                strong=comparison("primary","strong")
                passed=(strong["paired"]["gain"]>=.02 and strong["paired"]["ci95"][0]>0 and
                        not any(x["unfinished"] for x in strong["summary"].values()))
                report["decision"]="smoke only" if a.smoke else ("promote" if passed else "reject: no verified improvement on strong validation")
    report["wall_seconds_last_invocation"]=round(perf_counter()-start,2)
    save(a.output,report)
    print(report["decision"],flush=True)

if __name__=="__main__":
    main()
