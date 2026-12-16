"""Fit opponent replenishment trade terms, including structural and shuffled controls."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output
from time import perf_counter

from planning_replenishment import ARCH,policy
import train_discard_horizon as runner
from train_planning_v2 import paired, save, scores

ARMS = {
    "structural": (.58,.74,"structure"),
    "observed": (.58,.74,"observed"),
    "shuffled": (.58,.74,"shuffled"),
    "observed-strong": (.94,1.17,"observed"),
}
PANELS = {
    "fit_mixed": (17011000,36,"strong"),
    "fit_strict": (17012000,30,"conservative"),
    "selection_mixed": (17014000,60,"strong"),
    "selection_strict": (17015000,30,"conservative"),
    "selection_mirror": (17016000,30,"mirror"),
    "screen": (17021000,108,"strong"),
    "conservative": (17031000,108,"conservative"),
    "mirror": (17041000,256,"mirror"),
    "strong": (17051000,756,"strong"),
}
CONTROL = "planning-robust-evolution-70"
PIN = "be57a94d82ebab00aa8c2f4fb9cb51b610ec8737d13ad8601e1ebede90aee13d"


def init(root, control, graph):
    runner.policy = policy
    runner.init(root, control, graph)


def model(control, arm):
    scale, opponent, mode = arm
    cfg=deepcopy(control)
    cfg.pop("experiment",None)
    cfg.update(architecture=ARCH,replenishment=dict(scale=scale,opponent=opponent,mode=mode))
    policy(1,0,cfg)
    return cfg


def fitness(by_mode, label):
    results = {m: paired(rows[label], rows["incumbent"])["gain"] for m,rows in by_mode.items()}
    weights = {"mixed": .65, "strict": .20, "mirror": .15} if "mirror" in results else {"mixed":.75, "strict":.25}
    eligible = (results["mixed"]>0 and min(results.values())>=-.04 and
                all(not row[3] for p in by_mode.values() for k in (label,"incumbent") for row in p[k]))
    return {"gains": results, "fitness": sum(weights[m]*g for m,g in results.items()),
            "eligible": eligible}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args(); start=perf_counter()
    raw=lambda k:(a.pages/"models"/(k+".json")).read_bytes()
    champion=raw(CONTROL)
    assert sha256(champion).hexdigest()==PIN
    control=json.loads(champion)
    roster={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    blocks=[set(range(s,s+n)) for s,n,_ in PANELS.values()]
    assert len(set.union(*blocks))==sum(map(len,blocks))
    assert all(n%6==0 for _,n,m in PANELS.values() if m!="mirror")
    initial={k:model(control,arm) for k,arm in ARMS.items()}
    ref=[("incumbent",control)]
    meta=dict(experiment="Fit bilateral trade scoring with observed player commodity replenishment, port substitutions, and a shuffled-history control",
         incumbent=CONTROL,incumbent_architecture=control["architecture"],incumbent_config=control,
         incumbent_config_sha256=PIN,
         graph_sha256=sha256(graph).hexdigest(),
         simulator_sha256=sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
         pages_revision=check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip(),
         pages_tree=check_output(["git","-C",str(a.pages),"rev-parse","HEAD:docs"],text=True).strip(),
         ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
         rules=dict(panels=PANELS,arms=ARMS,normal_dice=True,focal_seats=4,
                    fit_weights=[.75,.25],selection_weights=[.65,.20,.15],selection_min_regime=-.04,
                    mandatory_controls=["structural","observed","shuffled"], optional_strong_profile=True,
                    screen_minimum_gain=.015,mirror_lower_ci_minimum=-.03,
                    primary_minimum_gain=.02,primary_lower_ci_minimum=0),
         fit_configs=initial)
    meta=json.loads(json.dumps(meta))
    report=json.loads(a.output.read_text()) if a.output.exists() else meta.copy()
    if any(report.get(k)!=v for k,v in meta.items()):raise ValueError("Mismatched run inputs")
    if report.get("decision"):return
    save(a.output,report)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
         initargs=(str(a.pages/"runtime"),control,graph)) as pool:
        def sample(k,models):
            row_key=k+"_boards_raw"
            seed,count,mode=PANELS[k]
            if row_key not in report:
                panel=runner.run(pool,models,seed,count,mode,k+"_partial",a.output,report)
                report[row_key]=panel
                report[k]={n:scores(rs) for n,rs in panel.items()}
                save(a.output,report)
                print(k,{n:scores(rs)["wins"] for n,rs in panel.items()},flush=True)
            return report[row_key]
        first={m:sample("fit_"+m,list(initial.items())+ref) for m in ("mixed","strict")}
        fit={k:fitness(first,k) for k in initial}
        short=["structural","observed","shuffled"]
        if fit["observed-strong"]["eligible"] and fit["observed-strong"]["fitness"]>fit["observed"]["fitness"]:
            short.append("observed-strong")
        children={k:initial[k] for k in short}
        report.update(fit_scores=fit,shortlist=short,selection_pool=children)
        second={m:sample("selection_"+m,list(children.items())+ref) for m in ("mixed","strict","mirror")}
        ranking={k:fitness(second,k) for k in children}
        eligible=[k for k in children if k!="shuffled" and ranking[k]["eligible"] and ranking[k]["fitness"]>0.
                  and (k=="structural" or ranking[k]["fitness"]>max(ranking["structural"]["fitness"],
                                                                  ranking["shuffled"]["fitness"]))]
        name_=max(eligible,key=lambda k:(ranking[k]["fitness"],k)) if eligible else None
        diagnostic=max((k for k in children if k!="shuffled"),key=lambda k:(ranking[k]["fitness"],k))
        candidate=children[name_] if name_ else None
        report.update(selection_fit=ranking,selected=name_,candidate=candidate,
                      diagnostic_candidate=children[diagnostic],diagnostic_label=diagnostic)
        save(a.output,report)
        if not candidate:
            report["decision"]="reject: no replenishment profile passed independent fitting floors"
        else:
            report["parameters"]=candidate["parameters"]
            def gate(k):
                panel=sample(k,[("candidate",candidate)]+ref)
                seed,count,_=PANELS[k]
                d=runner.describe(panel,seed,count)
                report[k]=d
                save(a.output,report)
                return d["paired"],any(s["unfinished"] for s in d["summary"].values())
            s,u=gate("screen")
            gate("conservative")
            if s["gain"]<.015 or u:
                report["decision"]="reject: replenishment missed champion screening"
            else:
                m,u=gate("mirror")
                if m["ci95"][0]<=-.03 or u:
                    report["decision"]="reject: mirror guardrail"
                else:
                    t,u=gate("strong")
                    report["decision"]="promote" if t["gain"]>=.02 and t["ci95"][0]>0 and not u else "reject: no verified strong gain"
    report["wall_seconds_last_invocation"]=round(perf_counter()-start,2)
    save(a.output,report)
    print(report["decision"],flush=True)


if __name__=="__main__":
    main()
