"""Fit one midgame switch from a visible point to a hidden development card."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output
from time import perf_counter

from planning_visible_lead import ARCH,policy
import train_discard_horizon as runner
from train_planning_v2 import paired, save, scores
from statistics import median
from run import simulate
import validate_strong as standard

CALIBRATION=(16510000,18)
ARM_NAMES=("state","sham","hidden")
PANELS = {
    "fit_mixed": (16511000,24,"strong"),
    "fit_strict": (16512000,24,"conservative"),
    "selection_mixed": (16514000,48,"strong"),
    "selection_strict": (16515000,24,"conservative"),
    "selection_mirror": (16516000,24,"mirror"),
    "screen": (16521000,108,"strong"),
    "conservative": (16531000,108,"conservative"),
    "mirror": (16541000,256,"mirror"),
    "strong": (16551000,756,"strong"),
}
CONTROL = "planning-robust-evolution-70"
PIN = "be57a94d82ebab00aa8c2f4fb9cb51b610ec8737d13ad8601e1ebede90aee13d"


def init(root, control, graph):
    runner.policy = policy
    runner.init(root, control, graph)


def model(control,mode,cut=0.,rate=0.):
    cfg=deepcopy(control)
    cfg.pop("experiment",None)
    cfg.update(architecture=ARCH,visible_lead=dict(mode=mode,cut=cut,rate=rate))
    policy(1,0,cfg)
    return cfg


def observe(job):
    seed,i,control=job
    rows=[]
    for p in range(4):
        bots=runner.seats_for(model(control,"public"),seed,p,standard.ORDERS[i%6])
        g,_=simulate(seed,bots=bots,resource_observers=True)
        assert g.winner is not None
        rows.append(bots[p].markers)
    return seed,rows


def comparisons(rows):
    return {m:{k:paired(f["state"],f[k]) for k in ("incumbent","sham","hidden")}
            for m,f in rows.items()}


def eligible(rows):
    summary=comparisons(rows)
    mixed=summary["mixed"]
    if (mixed["incumbent"]["gain"]<=0 or
        min(mixed[k]["gain"] for k in ("sham","hidden"))<=0):
        return False
    if any(p["incumbent"]["gain"]<-.04 for p in summary.values()):
        return False
    return all(not r[3] for v in rows.values() for arm in v.values() for r in arm)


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
    ref=[("incumbent",control)]
    meta=dict(experiment="Competing build-versus-buy plans at a contested visible lead, conditioned on predicted exposure to a rival robber",
         incumbent=CONTROL,incumbent_architecture=control["architecture"],incumbent_config=control,
         incumbent_config_sha256=PIN,
         graph_sha256=sha256(graph).hexdigest(),
         simulator_sha256=sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
         pages_revision=check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip(),
         pages_tree=check_output(["git","-C",str(a.pages),"rev-parse","HEAD:docs"],text=True).strip(),
         ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
         rules=dict(panels=PANELS,arms=ARM_NAMES,calibration=CALIBRATION,normal_dice=True,focal_seats=4,
                    selection_min_regime=-.04,required_held_mixed_controls=["incumbent","hidden","sham"],
                    screen_minimum_gain=.015,mirror_lower_ci_minimum=-.03,
                    primary_minimum_gain=.02,primary_lower_ci_minimum=0),
         mode_notes="Incumbent supplied visible build, fixed hidden always buys, sham buys at calibrated frequency independent of pressure.")
    meta=json.loads(json.dumps(meta))
    report=json.loads(a.output.read_text()) if a.output.exists() else meta.copy()
    if any(report.get(k)!=v for k,v in meta.items()):raise ValueError("Mismatched run inputs")
    if report.get("decision"):return
    save(a.output,report)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
         initargs=(str(a.pages/"runtime"),control,graph)) as pool:
        if "calibration" not in report:
            start_cal,n=CALIBRATION
            cal=list(pool.map(observe,((start_cal+i,i,control) for i in range(n)),chunksize=2))
            x=[f for _,rows in cal for seat in rows for f in seat]
            cut=median(x) if x else 40.
            rate=sum(f>=cut for f in x)/len(x) if x else 0.
            report["calibration"]=dict(rows=cal,cut=cut,rate=rate,opportunities=len(x))
            save(a.output,report)
        cal=report["calibration"]
        initial={m:model(control,m,cal["cut"],cal["rate"]) for m in ARM_NAMES}
        report["fit_configs"]=initial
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
        report["fit_comparisons"]=comparisons(first)
        second={m:sample("selection_"+m,list(initial.items())+ref) for m in ("mixed","strict","mirror")}
        candidate=initial["state"] if cal["opportunities"]>=24 and eligible(second) else None
        report.update(selection_fit=comparisons(second),selected="state" if candidate else None,
                      candidate=candidate,diagnostic_candidate=initial["state"],diagnostic_label="state")
        save(a.output,report)
        if not candidate:
            report["decision"]="reject: no visible lead profile passed independent fitting floors"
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
                report["decision"]="reject: visible lead missed champion screening"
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
