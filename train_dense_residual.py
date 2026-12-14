"""Run whole-game gates only on a prequalified contrastive head."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from fit_dense_value import CONTROL,PIN
from planning_dense_residual import ARCH,policy
import train_discard_horizon as runner
from train_planning_v2 import scores,save

PANELS={
    "screen":(17521000,108,"strong"),
    "conservative":(17531000,108,"conservative"),
    "mirror":(17541000,256,"mirror"),
    "strong":(17551000,756,"strong"),
}


def init(root,control,graph):
    runner.policy=policy
    runner.init(root,control,graph)


def model(r):
    x=deepcopy(r["incumbent_config"])
    x.pop("experiment",None)
    x.update(architecture=ARCH,dense_value=r["prior"],
             dense_residual=dict(weights=r["coefficients"],threshold=r["threshold"]))
    policy(0,0,x)
    return x


def main():
    p=ArgumentParser(description=__doc__)
    for k in ("pages","fit","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    fit=json.loads(a.fit.read_text())
    control=fit["incumbent_config"];candidate=model(fit)
    cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    assert sha256(graph).hexdigest()==fit["graph_sha256"]
    assert sha256((a.pages/"models"/(CONTROL+".json")).read_bytes()).hexdigest()==PIN
    m=dict(experiment="Condition the dense proposal on paired terminal fork advantage",ruleset="classic-knight-preroll-v1",
        incumbent=CONTROL,incumbent_config=control,incumbent_config_sha256=PIN,
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        graph_sha256=fit["graph_sha256"],strong_opponents=[CONTROL,"graph-imitation","planning"],
        candidate=candidate if fit["eligible_profile"] else None,diagnostic_candidate=candidate,
        diagnostic_label="contrastive-dense-prior",fit=fit,
        rules=dict(panels=PANELS,screen_minimum_gain=.015,mirror_lower_ci_minimum=-.03,
                   primary_minimum_gain=.02,primary_lower_ci_minimum=0))
    m=json.loads(json.dumps(m))
    r=json.loads(a.output.read_text()) if a.output.exists() else m.copy()
    assert all(r.get(k)==v for k,v in m.items())
    if r.get("decision"):return
    if not fit["eligible_profile"]:
        r["decision"]="reject: the new action filter missed untouched paired support or outcome floors"
        save(a.output,r);print(r["decision"],flush=True);return
    save(a.output,r)
    names=[("candidate",candidate),("incumbent",control)]
    r["parameters"]=candidate["parameters"]
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),control,graph)) as pool:
        def gate(k):
            seed,n,mode=PANELS[k]
            raw=k+"_boards_raw"
            if raw not in r:r[raw]=runner.run(pool,names,seed,n,mode,k+"_partial",a.output,r)
            d=r[k]=runner.describe(r[raw],seed,n)
            save(a.output,r)
            print(k,{x:scores(y)["wins"] for x,y in r[raw].items()},d["paired"],flush=True)
            return d["paired"],any(s["unfinished"] for s in d["summary"].values())
        s,u=gate("screen")
        gate("conservative")
        if s["gain"]<.015 or u:
            r["decision"]="reject: dense residual missed whole-game screening"
        else:
            m,u=gate("mirror")
            if m["ci95"][0]<=-.03 or u:r["decision"]="reject: dense residual missed mirror guardrail"
            else:
                f,u=gate("strong")
                r["decision"]="promote" if f["gain"]>=.02 and f["ci95"][0]>0 and not u else "reject: no verified strong gain"
    save(a.output,r)
    print(r["decision"],flush=True)

if __name__=="__main__":
    main()
