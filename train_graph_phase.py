"""Run ordinary whole-game release gates only after causal phase selection."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from planning_graph_phase import ARCH,policy
from train_graph_student import inspect_panel
from train_planning_v2 import save
import train_discard_horizon as runner

PANELS=(("screen",17701000,108,"strong"),("conservative",17711000,108,"conservative"),
        ("mirror",17721000,256,"mirror"),("strong",17731000,756,"strong"))

def init(root,c,graph):
    runner.policy=policy
    runner.init(root,c,graph)

def main():
    q=ArgumentParser(description=__doc__)
    for x in ("pages","fit","output"):q.add_argument("--"+x,type=Path,required=True)
    q.add_argument("--workers",type=int,default=7)
    a=q.parse_args()
    fit=json.loads(a.fit.read_text())
    c=fit["incumbent_config"];candidate=fit["candidate"]
    assert sha256((a.pages/"models"/(fit["incumbent"]+".json")).read_bytes()).hexdigest()==fit["incumbent_config_sha256"]
    cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    assert sha256(graph).hexdigest()==fit["graph_sha256"]
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(fit,panels=PANELS,
            strong_opponents=[fit["incumbent"],"graph-imitation","planning"],parameters=c["parameters"])
    diagnostic={**fit["proposal"],"architecture":ARCH,"graph_phases":[fit["frozen_bucket"] or "main_road"]}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        if not candidate:r["decision"]="reject: no placement phase passed causal prequalification"
        else:
            for k,seed,n,mode in PANELS:
                if k not in r:
                    rows=runner.run(pool,[("candidate",candidate),("incumbent",c)],seed,n,mode,k+"_partial",a.output,r)
                    r[k]=runner.describe(rows,seed,n)
                    save(a.output,r)
                panel=r[k];g=panel["paired"]
                inf=any(x["unfinished"] for x in panel["summary"].values())
                print(k,panel["summary"],g,flush=True)
                if k=="screen" and (g["gain"]<.015 or inf):r["screen_failed"]=True
                if k=="conservative" and r.get("screen_failed"):
                    r["decision"]="reject: mixed screening floor";break
                if k=="mirror" and (inf or g["ci95"][0]<=-.03):
                    r["decision"]="reject: mirror guard";break
                if k=="strong":
                    r["decision"]="promote" if not inf and g["gain"]>=.02 and g["ci95"][0]>0 else "reject: strong validation"
        r["diagnostic_candidate"]=diagnostic
        if "audit" not in r:
            r["audit"]={mode:inspect_panel(pool,candidate or diagnostic,c,start,12,mode,True)
                        for mode,start in (("mixed",17741000),("strict",17741500),("mirror",17742000))}
    save(a.output,r)
    print(r["decision"],flush=True)
if __name__=="__main__":main()
