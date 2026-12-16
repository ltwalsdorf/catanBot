"""Test public evidence of willingness to pay a trade premium."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output
from time import perf_counter
import train_discard_horizon as runner
from train_planning_v2 import paired,save,scores
from planning_trade_appetite import ARCH,FEATURES
from fit_trade_appetite import fit,init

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
    control=json.loads(cfgpath.read_text())
    assert sha256(cfgpath.read_bytes()).hexdigest()=="be57a94d82ebab00aa8c2f4fb9cb51b610ec8737d13ad8601e1ebede90aee13d"
    graph=(a.pages/catalog["graph-imitation"]["path"]).read_bytes()
    alternate_labels=("planning-winning-offer-55","planning-counteroffer-20","planning-trade-defense-36")
    alternate=tuple(json.loads((a.pages/catalog[k]["path"]).read_text()) for k in alternate_labels)
    calibration={"ordinary":(13311000,92),"mixed_strict":(13313000,70),"alternate":(13315000,54)}
    schedule={"screen":(13321000,108,"strong"),"conservative":(13331000,108,"conservative"),
         "mirror":(13341000,256,"mirror"),"strong":(13351000,756,"strong")}
    schedule.update(fit_mixed=(13317000,54,"strong"),fit_strict=(13318000,42,"conservative"))
    if a.smoke:
        calibration={k:(s+500000,3) for k,(s,n) in calibration.items()}
        schedule={k:(s+500000,2,r) for k,(s,n,r) in schedule.items()}
    ranges=[set(range(s,s+n)) for s,n,*_ in [*schedule.values(),*calibration.values()]]
    assert len(set.union(*ranges))==sum(map(len,ranges))
    meta={"experiment":"Public revealed preference for a domestic trade premium","incumbent":ident,
          "incumbent_config":control,"incumbent_architecture":control["architecture"],
          "incumbent_config_sha256":sha256(cfgpath.read_bytes()).hexdigest(),
          "simulator_sha256":sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
          "graph_sha256":sha256(graph).hexdigest(),
          "pages_tree":check_output(["git","-C",str(a.pages),"rev-parse","HEAD:docs"],text=True).strip(),
          "pages_revision":check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip(),
          "ruleset":"classic-knight-preroll-v1","strong_opponents":[ident,"graph-imitation","planning"],
          "features":FEATURES,"calibration_schedule":calibration,"alternate_policies":alternate_labels,"rules":{"panels":schedule,"focal_seats":4,"screen_gain":.015,
          "strong_gain":.02,"strong_ci_floor":0,"mirror_ci_floor":-.03,
          "normal_dice":True,"strict_opponents":"reject or cancel giving away net cards"},"smoke":a.smoke}
    report=json.loads(a.output.read_text()) if a.output.exists() else json.loads(json.dumps(meta))
    if report.get("decision"):return
    if any(report.get(k)!=v for k,v in json.loads(json.dumps(meta)).items()):
        raise ValueError("Cannot mix experiment revisions")
    ref=[("incumbent",control)]
    save(a.output,report)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
         initargs=(str(a.pages/"runtime"),control,graph,alternate)) as pool:
        models,context=fit(pool,a,report,calibration,save)
        if not models and not a.smoke:
            report.update(decision="reject: public trade history did not improve held-out calibration",
                          candidate=None,wall_seconds_last_invocation=round(perf_counter()-start,2))
            save(a.output,report)
            print(report["decision"],flush=True)
            return
        models=models or [("history-smoke",[0.]*len(FEATURES))]
        context=context or [0.]*len(FEATURES)
        profiles=((.5,.35,0.),(.9,.35,0.),(.65,.3,.75),(.9,.28,.75))
        configs={f"{head}:{i}":{**control,"architecture":ARCH,
            "trade_appetite":dict(weights=weights,context=context,blend=blend,floor=floor,anchor=anchor)}
            for head,weights in models for i,(blend,floor,anchor) in enumerate(profiles)}
        def sample(k,models):
            raw=k+"_boards_raw"
            s,n,m=schedule[k]
            if raw not in report:
                report[raw]=runner.run(pool,models,s,n,m,k+"_partial",a.output,report)
                report[k]={n:scores(x) for n,x in report[raw].items()}
                save(a.output,report)
                print(k,{t:r["wins"] for t,r in report[k].items()},flush=True)
            return report[raw]
        fits=[sample(k,[*configs.items(),*ref]) for k in ("fit_mixed","fit_strict")]
        fit_rank={}
        for key in configs:
            m,z=(paired(panel[key],panel["incumbent"]) for panel in fits)
            fit_rank[key]={"mixed":m,"strict":z,"fitness":.75*m["gain"]+.25*z["gain"]+
                         .20*min(0.,m["gain"],z["gain"]),
                         "eligible":not any(scores(p[n])["unfinished"] for p in fits for n in (key,"incumbent"))}
        selected=max(configs,key=lambda k:(fit_rank[k]["eligible"],fit_rank[k]["fitness"],
                     -int(k.split(":")[1])))
        candidate=configs[selected]
        report.update(selected=selected,candidate=candidate,parameters=candidate["parameters"],
                      fitted_profiles=configs,fit_ranking=fit_rank)
        save(a.output,report)
        def gate(k):
            s,n,_=schedule[k]
            result=runner.describe(sample(k,[("candidate",candidate),*ref]),s,n)
            report[k]=result
            save(a.output,report)
            print(k,result["paired"],flush=True)
            return result["paired"],any(r["unfinished"] for r in result["summary"].values())
        s,unfinished=gate("screen")
        gate("conservative")
        if not a.smoke and (s["gain"]<.015 or unfinished):
            report["decision"]="reject: trade appetite missed champion screen"
        else:
            m,unfinished=gate("mirror")
            if not a.smoke and (m["ci95"][0]<=-.03 or unfinished):
                report["decision"]="reject: incumbent mirror guardrail"
            else:
                t,unfinished=gate("strong")
                report["decision"]="smoke only" if a.smoke else (
                    "promote" if t["gain"]>=.02 and t["ci95"][0]>0 and not unfinished else
                    "reject: no verified gain against strong validation")
    report["wall_seconds_last_invocation"]=round(perf_counter()-start,2)
    save(a.output,report)
    print(report["decision"],flush=True)
if __name__=="__main__":main()
