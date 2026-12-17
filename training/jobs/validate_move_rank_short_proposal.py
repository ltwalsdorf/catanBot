"""Apply the published full-game release gates to a frozen diagnostic candidate."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from importlib import import_module
from pathlib import Path

from fit_dense_value import CONTROL, PIN
from validate_move_rank_stratified import PANELS
import train_discard_horizon as core
from train_planning_v2 import save


MODULES=("planning_move_rank_short_proposal","planning_move_rank_coverage")


def init(root, champ, graph, module):
    core.policy = import_module(module).policy
    core.init(root, champ, graph)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--audit",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--workers",default=7,type=int)
    p.add_argument("--seed",default=30455000,type=int)
    p.add_argument("--module",choices=MODULES,default=MODULES[0])
    a=p.parse_args()
    implementation=import_module(a.module)
    audit=json.loads(a.audit.read_bytes())
    docs=Path("docs")
    catalog={x["id"]:x for x in json.loads((docs/"bots.json").read_bytes())}
    exact=(docs/catalog[CONTROL]["path"]).read_bytes()
    if sha256(exact).hexdigest()!=PIN:
        raise ValueError("Unexpected incumbent")
    champ=json.loads(exact)
    graph=(docs/catalog["graph-imitation"]["path"]).read_bytes()
    candidate=audit["candidate"]
    config=candidate["move_rank"]
    if candidate!=dict(champ,architecture=implementation.ARCH,move_rank=config):
        raise ValueError("Only frozen rank heads and architecture may differ")
    (implementation.decode if hasattr(implementation,"decode") else implementation.settings)(config)
    meta=dict(candidate=candidate,seed=a.seed,incumbent=CONTROL,incumbent_sha256=PIN,
              strong_opponents=[CONTROL,"graph-imitation","planning"],ruleset="classic-knight-preroll-v1",
              audit_sha256=sha256(a.audit.read_bytes()).hexdigest(),dataset_sha256=audit["dataset_sha256"])
    report=json.loads(a.output.read_bytes()) if a.output.exists() else dict(meta)
    if any(report.get(k)!=v for k,v in meta.items()):
        raise ValueError("Incompatible checkpoint")
    if "decision" in report:
        print(report["decision"])
        return
    if not audit["eligible_for_screen"]:
        report["decision"]="insufficient independent support for frozen policy"
    else:
        with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),champ,graph,a.module)) as ex:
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
                if name=="mirror" and (not complete or g["ci95"][0]<=-.03):
                    report["decision"]="reject: mirror guardrail"
                if name=="strong":
                    report["decision"]="promote" if complete and g["gain"]>=.02 and g["ci95"][0]>0 else "reject: strong holdout"
                if "decision" in report:
                    break
    save(a.output,report)
    print(report["decision"],flush=True)


if __name__=="__main__":
    main()
