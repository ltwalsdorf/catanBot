"""Fit public score-trajectory schedules on paired full-game wins."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from subprocess import check_output
from planning_trajectory import ARCH,policy
from specialist_interactions import ranks,fingerprint
import train_discard_horizon as runner
from train_planning_v2 import save,scores

PROFILES={
    "constant":("constant",.95,.88,.58,.82,1.0),
    "snapshot":("snapshot",.95,.88,.58,.82,1.0),
    "trajectory":("trajectory",.95,.88,.58,.82,1.0),
    "tempo-only":("tempo-only",.95,.88,.58,.82,1.0),
    "trajectory-light":("trajectory",.95,.88,.58,.82,.56),
    "trajectory-growth":("trajectory",1.48,.35,.93,.82,1.0),
    "trajectory-denial":("trajectory",.50,.90,.36,1.45,1.10),
}

def build(c,k):
    mode,growth,dev,road,denial,scale=PROFILES[k]
    a=deepcopy(c)
    a.update(architecture=ARCH,trajectory=dict(mode=mode,growth=growth,dev=dev,road=road,denial=denial,scale=scale))
    policy(0,0,a)
    return a

def init(root,control,graph):
    runner.policy=policy
    runner.init(root,control,graph)

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args();start=perf_counter()
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    ident="planning-robust-evolution-70";raw=(a.pages/roster[ident]["path"]).read_bytes()
    assert sha256(raw).hexdigest()=="be57a94d82ebab00aa8c2f4fb9cb51b610ec8737d13ad8601e1ebede90aee13d"
    c=json.loads(raw)
    g=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    panels=dict(probe_mixed=(15011000,30,"strong"),probe_strict=(15012000,18,"conservative"),
        probe_mirror=(15013000,18,"mirror"),select_mixed=(15015000,48,"strong"),
        select_strict=(15016000,30,"conservative"),select_mirror=(15017000,28,"mirror"),
        screen=(15021000,108,"strong"),conservative=(15031000,108,"conservative"),
        mirror=(15041000,256,"mirror"),strong=(15051000,756,"strong"))
    if a.smoke:panels={k:(b+8200000,2,m) for k,(b,n,m) in panels.items()}
    assert len({i for b,n,_ in panels.values() for i in range(b,b+n)})==sum(n for _,n,_ in panels.values())
    report=dict(experiment="Whole-game trajectory schedules from public score history, with static and snapshot controls",
        incumbent=ident,incumbent_config=c,incumbent_architecture=c["architecture"],
        incumbent_config_sha256=sha256(raw).hexdigest(),graph_sha256=sha256(g).hexdigest(),
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        pages_revision=check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","-C",str(a.pages),"rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[ident,"graph-imitation","planning"],
        rules=dict(panels=panels,profiles=PROFILES,normal_dice=True,mixed_fit=.012,pooled_fit=.013,
                   weights=[.60,.20,.20],lower_fit=-.025,screen=.015,mirror_lower=-.03,strong=.02))
    report["smoke"]=a.smoke
    pop={k:build(c,k) for k in PROFILES};ref=[("incumbent",c)]
    report["fingerprints"]={k:fingerprint(v) for k,v in pop.items()}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),c,g)) as pool:
        def sample(k,configs):
            b,n,m=panels[k]
            rows=runner.run(pool,configs,b,n,m,k+"_partial",a.output,report)
            report[k]={"results":rows,"summary":{t:scores(x) for t,x in rows.items()}}
            save(a.output,report)
            print(k,{t:v["wins"] for t,v in report[k]["summary"].items()},flush=True)
            return rows
        regs=("mixed","strict","mirror")
        pilot={r:sample("probe_"+r,[*pop.items(),*ref]) for r in regs}
        first=ranks(pilot,pop)
        report["probe_rank"]=first
        assert all(d["eligible"] for d in first.values())
        order=sorted(pop,key=lambda k:-first[k]["fitness"])
        keys=tuple(dict.fromkeys(("constant","snapshot","trajectory",*order[:2])))
        held={r:sample("select_"+r,[*((k,pop[k]) for k in keys),*ref]) for r in regs}
        second=ranks(held,keys,True)
        report["select_rank"]=second
        # The model selection rule and arm budget are fixed before observing
        # separate whole-game selection boards; nonhistorical arms are controls.
        eligible=[k for k in keys if k not in ("constant","snapshot") and (a.smoke or (
            second[k]["eligible"] and second[k]["mixed"]["gain"]>=max(second[j]["mixed"]["gain"]
                                                        for j in ("constant","snapshot"))))]
        if not eligible:
            report.update(candidate=None,decision="reject: no trajectory policy cleared the independent fit criteria")
        else:
            name=max(eligible,key=lambda k:second[k]["fitness"])
            candidate=pop[name]
            report.update(candidate=candidate,selected=name,parameters=candidate["parameters"])
            save(a.output,report)
            def gate(k):
                b,n,_=panels[k]
                x=runner.describe(sample(k,[("candidate",candidate),*ref]),b,n)
                report[k]=x
                save(a.output,report)
                return x["paired"],any(t["unfinished"] for t in x["summary"].values())
            s,u=gate("screen");gate("conservative")
            if not a.smoke and (s["gain"]<.015 or u):
                report["decision"]="reject: trajectory champion screen"
            else:
                m,u=gate("mirror")
                if not a.smoke and (m["ci95"][0]<=-.03 or u):
                    report["decision"]="reject: trajectory mirror guardrail"
                else:
                    t,u=gate("strong")
                    report["decision"]="smoke only" if a.smoke else (
                        "promote" if t["gain"]>=.02 and t["ci95"][0]>0 and not u else "reject: no independent strong gain")
    report["wall_seconds"]=round(perf_counter()-start,2)
    save(a.output,report)
    print(report["decision"],flush=True)

if __name__=="__main__":main()
