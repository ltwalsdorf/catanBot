"""Two-stage factorial policy selection by independent multi-opponent self-play."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output
from time import perf_counter
from specialist_interactions import MODULES,REGIMES,FIXED,build,finalists,ranks,fingerprint
import train_discard_horizon as runner
from planning_winning_offer import policy
from train_planning_v2 import save,scores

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
    catalog={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    ident="planning-robust-evolution-70";path=a.pages/catalog[ident]["path"]
    control=json.loads(path.read_text())
    assert sha256(path.read_bytes()).hexdigest()=="be57a94d82ebab00aa8c2f4fb9cb51b610ec8737d13ad8601e1ebede90aee13d"
    graph=(a.pages/catalog["graph-imitation"]["path"]).read_bytes()
    schedule=dict(probe_mixed=(14511000,32,"strong"),probe_strict=(14512000,22,"conservative"),
                  probe_mirror=(14513000,18,"mirror"),select_mixed=(14515000,42,"strong"),
                  select_strict=(14516000,26,"conservative"),select_mirror=(14517000,24,"mirror"),
                  screen=(14521000,108,"strong"),conservative=(14531000,108,"conservative"),
                  mirror=(14541000,256,"mirror"),strong=(14551000,756,"strong"))
    if a.smoke:schedule={k:(s+500000,2,m) for k,(s,n,m) in schedule.items()}
    blocks=[set(range(s,s+n)) for s,n,_ in schedule.values()]
    assert len(set.union(*blocks))==sum(map(len,blocks))
    meta=dict(experiment="Two-stage factorial interactions of tactical specialists; ordinary and finish policies frozen",incumbent=ident,
         incumbent_config=control,incumbent_config_sha256=sha256(path.read_bytes()).hexdigest(),
         incumbent_architecture=control["architecture"],graph_sha256=sha256(graph).hexdigest(),
         simulator_sha256=sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
         pages_revision=check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip(),
         pages_tree=check_output(["git","-C",str(a.pages),"rev-parse","HEAD:docs"],text=True).strip(),
         ruleset="classic-knight-preroll-v1",strong_opponents=[ident,"graph-imitation","planning"],smoke=a.smoke,
         rules=dict(panels=schedule,modules=MODULES,protected_settings=FIXED,normal_dice=True,focal_seats=4,
                    selector_weights=[.60,.20,.20],selector_mixed=.012,selector_pooled=.013,selector_floor=-.025,
                    screen_gain=.015,mirror_ci_floor=-.03,strong_gain=.02,strong_ci_floor=0,
                    strict_opponents="reject giving away net cards"))
    report=json.loads(a.output.read_text()) if a.output.exists() else json.loads(json.dumps(meta))
    if any(report.get(k)!=v for k,v in json.loads(json.dumps(meta)).items()):raise ValueError("Mismatched fit revision")
    if report.get("decision"):return
    save(a.output,report)
    ref=[("incumbent",control)]
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),control,graph)) as pool:
        def sample(k,configs):
            raw=k+"_boards_raw"
            s,n,m=schedule[k]
            if raw not in report:
                report[raw]=runner.run(pool,configs,s,n,m,k+"_partial",a.output,report)
                report[k]={t:scores(v) for t,v in report[raw].items()}
                save(a.output,report)
                print(k,{t:v["wins"] for t,v in report[k].items()},flush=True)
            return report[raw]
        pop=[(k,build(control,[k])) for k in MODULES]
        report["initial_profiles"]={k:fingerprint(v) for k,v in pop}
        pilot={r:sample("probe_"+r,[*pop,*ref]) for r in REGIMES}
        first=ranks(pilot,[k for k,_ in pop])
        report["first_rank"]=first
        order=sorted((k for k,v in first.items() if v["eligible"]),key=lambda k:-first[k]["fitness"])
        assert len(order)==len(pop),"A fit profile produced an unfinished game"
        step=finalists(control,order)
        # Include individual components for every tested interaction.
        components={x for k,_ in step for x in k.split("+")}
        compare=dict(step)
        compare.update({k:c for k,c in pop if k in components})
        report["second_profiles"]={k:fingerprint(v) for k,v in compare.items()}
        held={r:sample("select_"+r,[*compare.items(),*ref]) for r in REGIMES}
        second=ranks(held,compare,True)
        report["second_rank"]=second
        report["interaction_residuals"]={k:{r:second[k][r]["gain"]-sum(second[x][r]["gain"] for x in k.split("+"))
                                               for r in REGIMES} for k in compare if "+" in k}
        eligible=[k for k in compare if a.smoke or second[k]["eligible"]]
        if not eligible:
            report.update(candidate=None,decision="reject: no specialist combination generalized on training-selection boards")
        else:
            selected=max(eligible,key=lambda k:second[k]["fitness"])
            candidate=compare[selected]
            report.update(candidate=candidate,selected=selected,parameters=candidate["parameters"])
            save(a.output,report)
            def gate(k):
                b,n,_=schedule[k]
                panel=runner.describe(sample(k,[("candidate",candidate),*ref]),b,n)
                report[k]=panel;save(a.output,report)
                print(k,panel["paired"],flush=True)
                return panel["paired"],any(t["unfinished"] for t in panel["summary"].values())
            s,u=gate("screen")
            gate("conservative")
            if not a.smoke and (s["gain"]<.015 or u):
                report["decision"]="reject: specialist interactions missed champion screen"
            else:
                m,u=gate("mirror")
                if not a.smoke and (m["ci95"][0]<=-.03 or u):
                    report["decision"]="reject: incumbent mirror guardrail"
                else:
                    t,u=gate("strong")
                    report["decision"]="smoke only" if a.smoke else (
                        "promote" if t["gain"]>=.02 and t["ci95"][0]>0 and not u else "reject: no verified strong gain")
    report["wall_seconds_last_invocation"]=round(perf_counter()-start,2)
    save(a.output,report)
    print(report["decision"],flush=True)

if __name__=="__main__":main()
