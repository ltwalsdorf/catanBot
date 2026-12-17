"""Play a frozen move ranker in fresh full games under the existing gates."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from fit_dense_value import CONTROL,PIN
from planning_move_rank_stratified import ARCH,NAMES,policy,settings
import train_discard_horizon as core
from train_planning_v2 import save

PANELS=(("screen",108,"strong",0),("strict",36,"conservative",1000),
        ("mirror",256,"mirror",2000),("strong",756,"strong",3000))


def init(root,champ,graph):
    core.policy=policy
    core.init(root,champ,graph)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--fit",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seed",required=True,type=int)
    p.add_argument("--workers",default=7,type=int)
    a=p.parse_args()
    f=json.loads(a.fit.read_text())
    if tuple(f["features"])!=NAMES:
        raise ValueError("Feature mismatch")
    d=f["held_choice_outcomes"]
    e,t=d["owned_economy"],d["incoming_trade"]
    docs=Path("docs")
    i={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    champbytes=(docs/i[CONTROL]["path"]).read_bytes()
    if sha256(champbytes).hexdigest()!=PIN:
        raise ValueError("Unexpected champion")
    graph=(docs/i["graph-imitation"]["path"]).read_bytes()
    champ=json.loads(champbytes)
    scope="all" if t["choices"]>=12 and min(t["tape_halves"])>0 else "economic"
    config=dict(coefficients=f["coefficients"],margin=f["margin"],scope=scope)
    settings(config)
    candidate=dict(champ,architecture=ARCH,move_rank=config)
    meta=dict(fit_sha256=sha256(a.fit.read_bytes()).hexdigest(),dataset_sha256=f["dataset_sha256"],
              seed=a.seed,candidate=candidate,incumbent=CONTROL,incumbent_sha256=PIN,
              ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"])
    report=json.loads(a.output.read_text()) if a.output.exists() else {**meta}
    if any(report.get(k)!=v for k,v in meta.items()):
        raise ValueError("Incompatible validation checkpoint")
    if report.get("decision"):
        return
    if e["choices"]<12 or f["held_error"]>=f["held_neutral_error"] or min(e["tape_halves"])<=0:
        report["decision"]="insufficient board-disjoint ranking support; grow data"
        save(a.output,report)
        print(report["decision"],flush=True)
        return
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),champ,graph)) as ex:
        for name,n,mode,offset in PANELS:
            s=a.seed+offset
            if name not in report:
                rows=core.run(ex,[("incumbent",champ),("candidate",candidate)],s,n,mode,
                              name+"_partial",a.output,report)
                report[name]=core.describe(rows,s,n)
                save(a.output,report)
            g=report[name]["paired"]
            complete=not any(x["unfinished"] for x in report[name]["summary"].values())
            print(name,g,flush=True)
            if name=="screen" and (not complete or g["gain"]<.015):
                report["decision"]="reject: champion screen"
                break
            if name=="mirror" and (not complete or g["ci95"][0]<=-.03):
                report["decision"]="reject: mirror guardrail"
                break
            if name=="strong":
                report["decision"]="promote" if complete and g["gain"]>=.02 and g["ci95"][0]>0 else "reject: strong holdout"
    save(a.output,report)
    print(report["decision"],flush=True)


if __name__=="__main__":
    main()
