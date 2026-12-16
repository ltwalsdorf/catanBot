"""Fit a single useful follow-up after a completed domestic trade."""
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
from planning_second_deal import ARCH,FEATURES,KEYS,policy
from fit_second_deal import support

# Only the focal probe uses the new strategy. The incumbent and rivals are exact.
def init(root,control,graph):
    runner.policy=policy
    runner.init(root,control,graph)

PROFILES={
    "compact":(.13,.11,1,False,False,False),
    "balanced":(.12,.09,2,False,False,False),
    "with-buy":(.11,.10,2,True,False,False),
    "narrow":(.20,.14,1,False,False,False),
    "wide":(.08,.055,2,False,False,False),
    "finish-only":(.12,.09,2,False,True,False),
}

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
    schedule={"fit1_mixed":(12811000,36,"strong"),"fit1_strict":(12814000,24,"conservative"),
         "fit2_mixed":(12812000,48,"strong"),"fit2_strict":(12815000,36,"conservative"),
         "screen":(12821000,108,"strong"),"conservative":(12831000,108,"conservative"),
         "mirror":(12841000,256,"mirror"),"strong":(12851000,756,"strong")}
    support_schedule={"mixed":(12816000,90,False),"strict":(12817000,60,True)}
    if a.smoke:support_schedule={k:(s+500000,5,t) for k,(s,n,t) in support_schedule.items()}
    if a.smoke:schedule={k:(s+500000,2,r) for k,(s,n,r) in schedule.items()}
    ranges=[set(range(s,s+n)) for s,n,_ in [*schedule.values(),*support_schedule.values()]]
    assert len(set.union(*ranges))==sum(map(len,ranges))
    cfgs={n:{**control,"architecture":ARCH,
        "second_deal":dict(zip(KEYS,c))}
        for n,c in PROFILES.items()}
    meta={"experiment":"One post-confirmation targeted trade to fund a build or certified finish","incumbent":ident,
          "incumbent_config":control,"incumbent_architecture":control["architecture"],
          "incumbent_config_sha256":sha256(cfgpath.read_bytes()).hexdigest(),
          "simulator_sha256":sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
          "graph_sha256":sha256(graph).hexdigest(),
          "pages_tree":check_output(["git","-C",str(a.pages),"rev-parse","HEAD:docs"],text=True).strip(),
          "pages_revision":check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip(),
          "ruleset":"classic-knight-preroll-v1","strong_opponents":[ident,"graph-imitation","planning"],
          "features":FEATURES,"configs":cfgs,"support_schedule":support_schedule,"rules":{"panels":schedule,"focal_seats":4,"screen_gain":.015,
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
        support(pool,report,save,a.output,support_schedule)
        exposure=report["support"]
        if not a.smoke and (exposure["mixed"]["quotes"]<25 or exposure["strict"]["quotes"]<15 or
                            any(d["unfinished"] for d in exposure.values())):
            report.update(decision="reject: too few lawful follow-up quotes after a confirmed trade",
                          candidate=None,wall_seconds_last_invocation=round(perf_counter()-start,2))
            save(a.output,report)
            return
        def sample(k,models):
            raw=k+"_boards_raw"
            s,n,m=schedule[k]
            if raw not in report:
                report[raw]=runner.run(pool,models,s,n,m,k+"_partial",a.output,report)
                report[k]={n:scores(x) for n,x in report[raw].items()}
                save(a.output,report)
                print(k,{t:r["wins"] for t,r in report[k].items()},flush=True)
            return report[raw]
        def fit(stage,names):
            rows=[sample(f"fit{stage}_{t}",[*((n,cfgs[n]) for n in names),*ref])
                   for t in ("mixed","strict")]
            out={}
            for n in names:
                m,c=(paired(r[n],r["incumbent"]) for r in rows)
                out[n]={"mixed":m,"strict":c,
                        "fitness":.75*m["gain"]+.25*c["gain"]+min(0,m["gain"],c["gain"])*.25,
                        "eligible":not any(scores(r[k])["unfinished"] for r in rows for k in (n,"incumbent"))}
            report[f"fit{stage}_ranking"]=out
            save(a.output,report)
            return sorted(names,key=lambda n:(out[n]["eligible"],out[n]["fitness"],n),reverse=True)
        top=fit(1,list(cfgs))
        finalists=fit(2,top[:3])
        ident2=finalists[0]
        candidate=cfgs[ident2]
        report.update(selected=ident2,candidate=candidate,parameters=candidate["parameters"])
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
            report["decision"]="reject: second deal missed champion screen"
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
