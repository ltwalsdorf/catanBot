"""Jointly fit Knight acquisition/usage and a frozen public robber forecast."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from fit_dense_value import CONTROL,PIN
from planning_build_horizon import ARCH,policy
import train_discard_horizon as core
from train_planning_v2 import paired,save,scores

DONOR="challengers/200/challenger-200-build-horizon.json"
PROFILES={
    "frequent":{"parameters":{"buy_value":1.18,"army":1.30,"robber":1.08},"cards":{"knight":1.5}},
    "selective":{"parameters":{"buy_value":.88,"army":1.24,"robber":1.22},"cards":{"knight":.6}},
    "economical":{"parameters":{"buy_value":1.12,"army":.81,"robber":.86},"cards":{"knight":1.8}},
}
PANELS=dict(fit_mixed=(22747000,36,"strong"),fit_strict=(22748000,24,"conservative"),
            screen=(22761000,108,"strong"),conservative=(22771000,108,"conservative"),
            mirror=(22781000,256,"mirror"),strong=(22791000,756,"strong"))


def build(base,profile,head=None):
    c=deepcopy(base)
    c.pop("experiment",None)
    for category,factors in PROFILES.get(profile,{}).items():
        for k,v in factors.items():
            c[category][k]=round(c[category][k]*v,7)
    if head is not None:
        c.update(architecture=ARCH,build_horizon=deepcopy(head))
    policy(1,0,c)
    return c


def init(root,control,graph):
    core.policy=policy
    core.init(root,control,graph)


def ranks(panels):
    out={}
    for key in PROFILES:
        name=key+"-joint"
        controls=("incumbent","head-only",key+"-only")
        labels=(name,*controls)
        q={m:{k:paired(rows[name],rows[k])["gain"] for k in controls} for m,rows in panels.items()}
        average={k:.75*q["mixed"][k]+.25*q["strict"][k] for k in controls}
        interaction={}
        for m,rows in panels.items():
            rates={k:scores(rows[k])["rate"] for k in labels}
            interaction[m]=rates[name]-rates[key+"-only"]-rates["head-only"]+rates["incumbent"]
        finite=all(not x[3] for p in panels.values() for k in labels for x in p[k])
        score=min(average.values())
        out[name]=dict(gains=q,weighted_gains=average,interaction=interaction,fitness=score,
            eligible=finite and q["mixed"]["incumbent"]>0 and q["strict"]["incumbent"]>=-.04 and score>0)
    return out


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--pages",required=True,type=Path)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    sha=lambda x:sha256(x).hexdigest()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes()
    assert sha(raw)==PIN
    base=json.loads(raw)
    cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    previous=(Path(__file__).resolve().parents[2]/"experiments"/DONOR).read_bytes()
    donor=json.loads(previous)
    head=donor["diagnostic_candidate"]["build_horizon"]
    assert donor["incumbent_config_sha256"]==PIN and donor["decision"]=="reject: strong"
    assert donor["diagnostic_candidate"]["architecture"]==ARCH
    assert head["gain"]==3.
    arms={"incumbent":base,"head-only":build(base,None,head)}
    for name in PROFILES:
        arms[name+"-only"]=build(base,name)
        arms[name+"-joint"]=build(base,name,head)
    assert len({n for s,b,_ in PANELS.values() for n in range(s,s+b)})==sum(b for s,b,_ in PANELS.values())
    meta=dict(experiment=208,objective=__doc__,incumbent=CONTROL,incumbent_config=base,
        incumbent_config_sha256=PIN,graph_sha256=sha(graph),simulator_sha256=sha(Path("simulator.py").read_bytes()),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        donor=DONOR,donor_sha256=sha(previous),panels=PANELS,profiles=PROFILES,fit_population=arms,
        design="Reuse Ch200 frozen public risk head and gain, not its previously evaluated games. Fit coherent changes in development purchasing, Army incentive, knight usage and robber weighting jointly with that head on entirely fresh mixed and conservative tables. Compare to full incumbent, frozen head alone, and identical weights without the head. Protected winning lines and rules untouched. No post-hoc promotion of control arms.")
    meta=json.loads(json.dumps(meta))
    report=json.loads(a.output.read_text()) if a.output.exists() else meta.copy()
    assert all(report.get(k)==v for k,v in meta.items())
    if report.get("decision"):return
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
                             initargs=(str(a.pages/"runtime"),base,graph)) as pool:
        def sample(k,models):
            s,n,m=PANELS[k];rk=k+"_raw"
            if rk not in report:
                report[rk]=core.run(pool,list(models.items()),s,n,m,k+"_partial",a.output,report)
                report[k]={name:scores(rows) for name,rows in report[rk].items()}
                save(a.output,report)
            print(k,{name:scores(rows)["wins"] for name,rows in report[rk].items()},flush=True)
            return report[rk]
        panels={m:sample("fit_"+m,arms) for m in ("mixed","strict")}
        metrics=report["fit_ranks"]=ranks(panels)
        order=sorted(metrics,key=lambda k:(-metrics[k]["fitness"],k))
        chosen=next((k for k in order if metrics[k]["eligible"]),None)
        diagnostic=chosen or order[0]
        report.update(selected=chosen,diagnostic_candidate=arms[diagnostic],candidate=None)
        save(a.output,report)
        print("selection",chosen,metrics,flush=True)
        if chosen is None:
            report["decision"]="reject: no joint profile beat all three fit controls"
        else:
            for k in ("screen","conservative","mirror","strong"):
                s,n,_=PANELS[k]
                rows=sample(k,{"candidate":arms[chosen],"incumbent":base})
                report[k]=z=core.describe(rows,s,n)
                save(a.output,report)
                d=z["paired"];unfinished=any(x["unfinished"] for x in z["summary"].values())
                if k=="screen":
                    report["screen_failed"]=unfinished or d["gain"]<.015
                if k=="conservative" and report["screen_failed"]:
                    report["decision"]="reject: independent screen";break
                if k=="mirror" and (unfinished or d["ci95"][0]<=-.03):
                    report["decision"]="reject: mirror";break
                if k=="strong":
                    report["decision"]="promote" if not unfinished and d["gain"]>=.02 and d["ci95"][0]>0 else "reject: strong"
                    if report["decision"]=="promote":
                        report.update(candidate=arms[chosen],parameters=arms[chosen]["parameters"])
    save(a.output,report)
    print(report["decision"],flush=True)


if __name__=="__main__":main()
