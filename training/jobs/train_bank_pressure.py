"""Train how shared-bank stock should affect a legal bank trade or Plenty."""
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
from planning_bank_pressure import ARCH,FEATURES,policy
from fit_bank_pressure import fit

# Only the focal probe uses the new strategy. The incumbent and rivals are exact.
def init(root,control,graph):
    runner.policy=policy
    runner.init(root,control,graph)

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
    calibration={"mixed":(13611000,128,False),"strict":(13614000,90,True)}
    schedule={"screen":(13621000,108,"strong"),"conservative":(13631000,108,"conservative"),
         "mirror":(13641000,256,"mirror"),"strong":(13651000,756,"strong")}
    if a.smoke:
        calibration={k:(s+500000,6,x) for k,(s,n,x) in calibration.items()}
        schedule={k:(s+500000,2,r) for k,(s,n,r) in schedule.items()}
    ranges=[set(range(s,s+n)) for s,n,*_ in [*schedule.values(),*calibration.values()]]
    assert len(set.union(*ranges))==sum(map(len,ranges))
    meta={"experiment":"Shared bank supply pressure after bank trade or Plenty","incumbent":ident,
          "incumbent_config":control,"incumbent_architecture":control["architecture"],
          "incumbent_config_sha256":sha256(cfgpath.read_bytes()).hexdigest(),
          "simulator_sha256":sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
          "graph_sha256":sha256(graph).hexdigest(),
          "pages_tree":check_output(["git","-C",str(a.pages),"rev-parse","HEAD:docs"],text=True).strip(),
          "pages_revision":check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip(),
          "ruleset":"classic-knight-preroll-v1","strong_opponents":[ident,"graph-imitation","planning"],
          "features":FEATURES,"calibration_schedule":calibration,"rules":{"panels":schedule,"focal_seats":4,"screen_gain":.015,
          "strong_gain":.02,"strong_ci_floor":0,"mirror_ci_floor":-.03,
          "normal_dice":True,"strict_opponents":"reject or cancel giving away net cards"},"smoke":a.smoke}
    report=json.loads(a.output.read_text()) if a.output.exists() else json.loads(json.dumps(meta))
    if report.get("decision"):return
    if any(report.get(k)!=v for k,v in json.loads(json.dumps(meta)).items()):
        raise ValueError("Cannot mix experiment revisions")
    ref=[("incumbent",control)]
    save(a.output,report)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
         initargs=(str(a.pages/"runtime"),control,graph)) as pool:
        configs,ranking=fit(pool,a,report,calibration)
        if not configs and not a.smoke:
            support=report["fit_diagnostics"]
            n,m,_=support["support_floor"]
            reason=("reject: insufficient paired bank stock observations" if
                    support["eligible_fit"]<n or support["eligible_held"]<m else
                    "reject: no bank stock profile improved held-out production outcomes")
            report.update(decision=reason,
                          candidate=None,wall_seconds_last_invocation=round(perf_counter()-start,2))
            save(a.output,report)
            return
        selected=max(configs,key=lambda x:ranking[x]["terminal_utility_gain"]+
                     .30*ranking[x]["production_gain"]) if configs else "smoke-noop"
        patch=configs.get(selected,{"weights":[0.]*len(FEATURES),"floor":.08})
        candidate={**control,"architecture":ARCH,"bank_pressure":patch}
        report["qualified_profiles"]=configs
        def sample(k,models):
            raw=k+"_boards_raw"
            s,n,m=schedule[k]
            if raw not in report:
                report[raw]=runner.run(pool,models,s,n,m,k+"_partial",a.output,report)
                report[k]={n:scores(x) for n,x in report[raw].items()}
                save(a.output,report)
                print(k,{t:r["wins"] for t,r in report[k].items()},flush=True)
            return report[raw]
        report.update(selected=selected,candidate=candidate,parameters=candidate["parameters"])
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
            report["decision"]="reject: bank pressure missed champion screen"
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
