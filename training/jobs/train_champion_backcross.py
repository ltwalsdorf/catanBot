"""Factorial champion/predecessor backcross, then independent directional selection."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from subprocess import check_output
from time import perf_counter

from planning_winning_offer import policy
import train_discard_horizon as runner
from train_planning_v2 import paired, save, scores

GROUPS = {
    "income": ("production", "diversity", "city_resources"),
    "expansion": ("road_value", "road_reserve", "road_award"),
    "tactics": ("buy_value", "army", "trade", "trade_rival", "robber"),
}
PANELS = {
    "factor_mixed": (15711000, 36, "strong"),
    "factor_strict": (15712000, 24, "conservative"),
    "selection_mixed": (15714000, 60, "strong"),
    "selection_strict": (15715000, 36, "conservative"),
    "selection_mirror": (15716000, 36, "mirror"),
    "screen": (15721000, 108, "strong"),
    "conservative": (15731000, 108, "conservative"),
    "mirror": (15741000, 256, "mirror"),
    "strong": (15751000, 756, "strong"),
}
CONTROL = "planning-robust-evolution-70"
DONOR = "planning-winning-offer-55"
PIN = "be57a94d82ebab00aa8c2f4fb9cb51b610ec8737d13ad8601e1ebede90aee13d"


def init(root, control, graph):
    runner.policy = policy
    runner.init(root, control, graph)


def model(control, donor, mask, fraction):
    expected = {k for keys in GROUPS.values() for k in keys}
    if set(control["parameters"]) != expected or set(donor["parameters"]) != expected:
        raise ValueError("Weights do not match the common runtime")
    rest = lambda c: {k:v for k,v in c.items() if k not in {"parameters", "experiment"}}
    if rest(control) != rest(donor):
        raise ValueError("Backcross must keep all specialist and finish heads fixed")
    cfg = deepcopy(control)
    cfg.pop("experiment", None)
    for enabled, keys in zip(mask, GROUPS.values(), strict=True):
        if enabled:
            for k in keys:
                original = control["parameters"][k]
                prior = donor["parameters"][k]
                cfg["parameters"][k] = max(0., min(8., round(original + fraction * (prior-original), 8)))
    policy(1, 0, cfg)
    return cfg


def name(mask):
    return "".join(map(str, mask))


def fitness(by_mode, label):
    results = {m: paired(rows[label], rows["incumbent"])["gain"] for m,rows in by_mode.items()}
    weights = {"mixed": .65, "strict": .20, "mirror": .15} if "mirror" in results else {"mixed":.75, "strict":.25}
    eligible = (results["mixed"]>0 and min(results.values())>=-.04 and
                all(not row[3] for p in by_mode.values() for k in (label,"incumbent") for row in p[k]))
    return {"gains": results, "fitness": sum(weights[m]*g for m,g in results.items()),
            "eligible": eligible}


def interactions(rows):
    """Balanced factorial contrasts in absolute four-seat win rate (not causal across games)."""
    rates = {mask:scores(rows[mask if mask!="000" else "incumbent"])["rate"]
             for mask in map(name, product((0,1),repeat=3))}
    return {label: sum(rate * (1 if sum(mask[i]=="1" for i in axes)%2==len(axes)%2 else -1)
                       for mask,rate in rates.items())/4
            for label,axes in {"income":(0,),"expansion":(1,),"tactics":(2,),
                               "income:expansion":(0,1),"income:tactics":(0,2),
                               "expansion:tactics":(1,2),"three_way":(0,1,2)}.items()}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args(); start=perf_counter()
    raw=lambda k:(a.pages/"models"/(k+".json")).read_bytes()
    champion=raw(CONTROL); previous=raw(DONOR)
    assert sha256(champion).hexdigest()==PIN
    control=json.loads(champion); donor=json.loads(previous)
    roster={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    blocks=[set(range(s,s+n)) for s,n,_ in PANELS.values()]
    assert len(set.union(*blocks))==sum(map(len,blocks))
    masks={name(m):m for m in product((0,1),repeat=3) if any(m)}
    initial={k:model(control,donor,m,1.) for k,m in masks.items()}
    assert initial["111"]["parameters"]==donor["parameters"]
    ref=[("incumbent",control)]
    meta=dict(experiment="Full factorial backcross of exact same-runtime published finalists",
         incumbent=CONTROL,incumbent_architecture=control["architecture"],incumbent_config=control,
         incumbent_config_sha256=PIN,donor=DONOR,donor_sha256=sha256(previous).hexdigest(),
         graph_sha256=sha256(graph).hexdigest(),donor_config=donor,
         simulator_sha256=sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
         pages_revision=check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip(),
         pages_tree=check_output(["git","-C",str(a.pages),"rev-parse","HEAD:docs"],text=True).strip(),
         ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
         rules=dict(panels=PANELS,groups=GROUPS,normal_dice=True,focal_seats=4,
                    factor_weights=[.75,.25],selection_weights=[.65,.20,.15],selection_min_regime=-.04,
                    transfer_fractions=[.5,1.],shortlist_size=2,
                    screen_minimum_gain=.015,mirror_lower_ci_minimum=-.03,
                    primary_minimum_gain=.02,primary_lower_ci_minimum=0),
         factorial_configs=initial)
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
        first={m:sample("factor_"+m,list(initial.items())+ref) for m in ("mixed","strict")}
        fit={k:fitness(first,k) for k in initial}
        short=sorted(initial,key=lambda k:(fit[k]["eligible"],fit[k]["fitness"],k),reverse=True)[:2]
        children={k+("-half" if f==.5 else "-full"):model(control,donor,masks[k],f)
                  for k in short for f in (.5,1.)}
        report.update(factor_fit=fit,factor_shortlist=short,
                      factorial_contrasts={m:interactions(p) for m,p in first.items()},
                      selection_pool=children)
        second={m:sample("selection_"+m,list(children.items())+ref) for m in ("mixed","strict","mirror")}
        ranking={k:fitness(second,k) for k in children}
        eligible=[k for k in children if ranking[k]["eligible"] and ranking[k]["fitness"]>0.]
        name_=max(eligible,key=lambda k:(ranking[k]["fitness"],k)) if eligible else None
        diagnostic=max(children,key=lambda k:(ranking[k]["fitness"],k))
        candidate=children[name_] if name_ else None
        report.update(selection_fit=ranking,selected=name_,candidate=candidate,
                      diagnostic_candidate=children[diagnostic],diagnostic_label=diagnostic)
        save(a.output,report)
        if not candidate:
            report["decision"]="reject: no backcross passed independent fitting floors"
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
                report["decision"]="reject: backcross missed champion screening"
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
