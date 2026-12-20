"""Fit a small full-game factorial league over coordinated economic strategies."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from subprocess import check_output

import league_mix as league
import train_discard_horizon as runner
from planning_winning_offer import policy
from train_planning_v2 import save, scores

SEED=44547000
PANELS={"fit_strong":(SEED,24,"strong"),
        "fit_strict":(SEED+1000,24,"conservative"),
        "fit_offer":(SEED+2000,24,"offer"),
        "screen":(SEED+3000,108,"strong"),
        "strict_screen":(SEED+4000,108,"conservative")}
ECONOMY={"parameters":{"production":1.10,"diversity":.90,"city_resources":1.24,
                       "road_value":.92,"buy_value":1.07}}
MARKET={"parameters":{"trade":.88,"trade_rival":1.35},
        "trade_premium":{"premium":1.22,"minimum":1.08,"protection":1.20}}
PIN="be57a94d82ebab00aa8c2f4fb9cb51b610ec8737d13ad8601e1ebede90aee13d"
INCUMBENT="planning-robust-evolution-70"


def population(base):
    profiles={"incumbent":base}
    for e,m in product((-1,1),repeat=2):
        cfg=deepcopy(base)
        for group,direction in ((ECONOMY,e),(MARKET,m)):
            for section,weights in group.items():
                for key,factor in weights.items():
                    cfg[section][key]=round(base[section][key]*factor**direction,7)
        profiles[f"economy{e:+d}_market{m:+d}"]=cfg
    return profiles


def rank(fits):
    rows={}
    for name in fits["fit_strong"]:
        if name=="incumbent":
            continue
        deltas={k:pan[name]["wins"]-pan["incumbent"]["wins"] for k,pan in fits.items()}
        unfinished=sum(pan[who]["unfinished"] for pan in fits.values() for who in (name,"incumbent"))
        eligible=(not unfinished and deltas["fit_strong"]>=2 and min(deltas.values())>=0
                  and sum(deltas.values())>=6)
        rows[name]=dict(deltas=deltas,eligible=eligible,key=[min(deltas.values()),sum(deltas.values()),
                                                            deltas["fit_strong"],name])
    return rows


def initialize(root,base,graph,opponents):
    runner.policy=policy
    league.init(root,base,graph,opponents)


def replay(job):
    if job[-1]=="offer":
        return league.play(job)
    return runner.play(job)


def screen_pass(regular,strict):
    no_incomplete=all(r["unfinished"]==0 for panel in (regular,strict) for r in panel["summary"].values())
    return no_incomplete and regular["paired"]["gain"]>=.015 and strict["paired"]["gain"]>=0


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    d=Path("docs")
    cats={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    raw=lambda k:(d/cats[k]["path"]).read_bytes()
    base,graph=raw(INCUMBENT),raw("graph-imitation")
    if sha256(base).hexdigest()!=PIN:
        raise ValueError("Wrong incumbent")
    rivals={k:raw(i) for k,i in league.IDS.items()}
    cfgs=population(json.loads(base))
    metadata=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pins={k:sha256(b).hexdigest() for k,b in dict(champion=base,graph=graph,
              simulator=Path("simulator.py").read_bytes(),job=Path(__file__).read_bytes(),**rivals).items()},
        plan=PANELS,profiles=cfgs,ruleset="classic-knight-preroll-v1")
    meta=json.loads(json.dumps(metadata))
    report=json.loads(a.output.read_bytes()) if a.output.exists() else meta
    if any(report.get(k)!=v for k,v in meta.items()):
        raise ValueError("Changed experiment provenance")
    if "decision" in report:
        return
    with ProcessPoolExecutor(a.workers,initializer=initialize,
         initargs=(str(d/"runtime"),cfgs["incumbent"],graph,{k:json.loads(b) for k,b in rivals.items()})) as ex:
        for name,(seed,boards,mode) in PANELS.items():
            if name in report:
                continue
            if name.startswith("fit_"):
                subset=cfgs
            else:
                ranks=rank({k:v["summary"] for k,v in report.items() if k.startswith("fit_")})
                report["ranks"]=ranks
                eligible=[k for k,v in ranks.items() if v["eligible"]]
                if not eligible:
                    report["decision"]="No profile qualified across all three fit lineups"
                    break
                selected=max(eligible,key=lambda k:ranks[k]["key"])
                report["selected"]=selected
                save(a.output.with_suffix(".model.json"),cfgs[selected])
                subset={"candidate":cfgs[selected],"incumbent":cfgs["incumbent"]}
            jobs=((k,c,seed+i,i%6,mode) for i in range(boards) for k,c in subset.items())
            raw_rows={k:[] for k in subset}
            for k,r in ex.map(replay,jobs,chunksize=2):
                raw_rows[k].append(r)
            for rs in raw_rows.values():
                assert [r[0] for r in rs]==list(range(seed,seed+boards))
            if name.startswith("fit_"):
                report[name]=dict(summary={k:scores(v) for k,v in raw_rows.items()},results=raw_rows)
            else:
                report[name]=runner.describe(raw_rows,seed,boards)
            save(a.output,report)
            print(name,{k:v["wins"] for k,v in report[name]["summary"].items()},flush=True)
        if "decision" not in report:
            report["decision"]=("Qualified for independent mirror and final strong panels"
                                if screen_pass(report["screen"],report["strict_screen"])
                                else "Selected profile failed fresh champion screen")
    save(a.output,report)
    print(report["decision"],flush=True)


if __name__=="__main__":
    main()
