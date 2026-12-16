"""Prospective validation of the fixed Ch235 separate-budget profile; no refitting."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import gzip
import json
from pathlib import Path
from subprocess import check_output

from fit_dense_value import CONTROL,PIN
from train_trade_joint_budget import init
import train_discard_horizon as core
from train_planning_v2 import save

SOURCE=Path("experiments/challengers/235/challenger-235-trade-joint-budget.json")
SOURCE_SHA="0c188f44c7d75b5777834e8122849f5fc7f8f553424197b127b1ab64f577ccd8"
POLICY_SHA="2c4818029530e2606d1fbd3e88524458f0d66a0c45738285b04e138440d89f39"
PANELS={"screen":(25547000,108,"strong"),"conservative":(25548000,48,"conservative"),
        "mirror":(25549000,256,"mirror"),"strong":(25550000,756,"strong")}
PROFILE="weight-0.45-separate"


def run(args):
    a=args
    p=Path(a.pages)
    catalog={r["id"]:r for r in json.loads((p/"bots.json").read_text())}
    live=(p/catalog[CONTROL]["path"]).read_bytes()
    if sha256(live).hexdigest()!=PIN:
        raise ValueError("Live benchmark changed")
    champ=json.loads(live)
    source=SOURCE.read_bytes()
    code=Path('training/policies/planning_trade_joint_budget.py').read_bytes()
    if sha256(source).hexdigest()!=SOURCE_SHA or sha256(code).hexdigest()!=POLICY_SHA:
        raise ValueError("Archived model inputs changed")
    candidate=json.loads(source)["profiles"][PROFILE]
    if candidate["trade_joint_budget"]!={"joint":False,"weight":.45}:
        raise ValueError("Wrong locked profile")
    graph=(p/catalog["graph-imitation"]["path"]).read_bytes()
    meta=json.loads(json.dumps(dict(
        experiment="Prospective replication of fixed separate project budget",
        source=str(SOURCE),source_sha256=SOURCE_SHA,policy_sha256=POLICY_SHA,
        source_profile=PROFILE, incumbent=CONTROL,incumbent_config=champ,incumbent_config_sha256=PIN,
        candidate=candidate,parameters=candidate["parameters"],
        graph_sha256=sha256(graph).hexdigest(),
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        strong_opponents=[CONTROL,"graph-imitation","planning"],ruleset="classic-knight-preroll-v1",
        rules=dict(panels=PANELS,normal_dice=True,four_focal_seats=True,six_opponent_orders=True,
                   retuning=False,screen_min_gain=.015,mirror_ci_floor=-.03,strong_min_gain=.02,
                   strong_ci_floor=0,conservative_cannot_rescue=True))))
    report=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    if any(report.get(k)!=v for k,v in meta.items()):
        raise ValueError("Checkpoint has different locked inputs")
    if report.get("decision"):return
    raw=report.setdefault("raw",{})
    save(a.output,report)
    arms=[("candidate",candidate),("incumbent",champ)]
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(p/"runtime"),champ,graph)) as pool:
        def gate(k):
            seed,num,mode=PANELS[k]
            if k not in raw:
                raw[k]=core.run(pool,arms,seed,num,mode,k+"_partial",a.output,report)
            report[k]=core.describe(raw[k],seed,num)
            report[k].pop("results")
            save(a.output,report)
            stats=report[k]
            print(k,{n:r["wins"] for n,r in stats["summary"].items()},stats["paired"],flush=True)
            return stats["paired"],not any(x["unfinished"] for x in stats["summary"].values())
        screen,clean=gate("screen")
        gate("conservative")
        if not clean or screen["gain"]<.015:
            report["decision"]="reject: prospective ordinary screen"
        else:
            mirror,clean=gate("mirror")
            if not clean or mirror["ci95"][0]<=-.03:
                report["decision"]="reject: incumbent mirror"
            else:
                outcome,clean=gate("strong")
                report["decision"]="promote" if clean and outcome["gain"]>=.02 and outcome["ci95"][0]>0 else "reject: untouched strong holdout"
    z=a.output.with_suffix(".boards.json.gz")
    with z.open("wb") as f,gzip.GzipFile(fileobj=f,mode="wb",filename="",mtime=0) as g:
        g.write(json.dumps(raw,sort_keys=True,separators=(",",":")).encode())
    report["raw_sha256"]=sha256(z.read_bytes()).hexdigest()
    del report["raw"]
    save(a.output,report)
    print(report["decision"],flush=True)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("--pages",type=Path,default=Path("docs"))
    a.add_argument("--output",type=Path,required=True)
    a.add_argument("--workers",type=int,default=7)
    run(a.parse_args())
