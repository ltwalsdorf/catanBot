"""Fit one public-map routing split, then independently compare frozen policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean
from subprocess import check_output

from board import Board
from fit_dense_value import CONTROL,PIN
from planning_board_router import ARCH,FEATURES,geometry,alternate,policy
import train_discard_horizon as core
from train_planning_v2 import paired,save

BAND=24247000
PANELS={"fit":(BAND,120,"strong"),"screen":(BAND+2000,108,"strong"),
        "conservative":(BAND+3000,36,"conservative"),"mirror":(BAND+4000,256,"mirror"),
        "strong":(BAND+5000,756,"strong")}
MEMBER="experiments/challengers/200/challenger-200-build-horizon.json"
MEMBER_PIN="e253698d26199c96f93e4491f334862f0c4acf01bfe13432d982628d27cef9db"


def init(*args):
    core.policy=policy
    core.init(*args)


def candidates(rows):
    assert [x[0] for x in rows["pilot"]]==[x[0] for x in rows["incumbent"]]
    data=[]
    for b,c in zip(rows["incumbent"],rows["pilot"]):
        if b[3] or c[3]:continue
        data.append((b[0],geometry(Board.generate(Random(b[0]))),(c[1]-b[1])/4))
    # Quartiles from fit-only public features, not from outcomes or held boards.
    records=[]
    for j,k in enumerate(FEATURES):
        v=sorted(d[1][j] for d in data)
        for split in sorted({v[len(v)*i//4] for i in (1,2,3)}):
            for direction in ("low","high"):
                agree=[(x<=split if direction=="low" else x>split) for x in (t[1][j] for t in data)]
                on=[r for r,f in zip(data,agree) if f]
                off=[r for r,f in zip(data,agree) if not f]
                if not on or not off:continue
                gains=[]
                for half in range(2):
                    z=[r for r in on if ((r[0]-BAND)//6)%2==half]
                    y=[r for r in off if ((r[0]-BAND)//6)%2==half]
                    gains.append([len(z),len(y),sum(r[2] for r in z)/60,-sum(r[2] for r in y)/60])
                both=[sum(z[2] for z in on)/len(data),-sum(z[2] for z in off)/len(data)]
                valid=(all(min(s[0],s[1])>=10 and min(s[2],s[3])>=0 for s in gains)
                      and min(both)>=.005)
                records.append(dict(rule=dict(feature=k,direction=direction,split=split),
                      coverage=[len(on),len(off)],gain_vs_frozen_members=both,
                      split_checks=gains,qualified=valid))
    return records


def select(trials):
    valid=[r for r in trials if r["qualified"]]
    best=max(valid,key=lambda r:(min(r["gain_vs_frozen_members"]),sum(r["gain_vs_frozen_members"])),
             default=None)
    return best and best["rule"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("pages","output","raw","checkpoint"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    main=a.pages/"models"/(CONTROL+".json")
    incumbent=json.loads(main.read_text())
    assert sha256(main.read_bytes()).hexdigest()==PIN
    pilot=json.loads(Path(MEMBER).read_text())["diagnostic_candidate"]
    assert sha256(json.dumps(pilot,sort_keys=True,separators=(",",":")).encode()).hexdigest()==MEMBER_PIN
    roster={m["id"]:m for m in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    header=dict(experiment=223,incumbent=CONTROL,incumbent_sha256=PIN,pilot_sha256=MEMBER_PIN,
        revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        graph_sha256=sha256(graph).hexdigest(),ruleset="classic-knight-preroll-v1",
        panels=json.loads(json.dumps(PANELS)),features=list(FEATURES),
        design="Fit a single public board threshold on all four focal seats' paired full-game wins. Route whole game to the frozen Ch200 build forecast or the live champion. Candidate thresholds use three fit-only quartiles, both signs, and support >=10 boards on both sides in each alternating six-board fit block parity. Each parity must give nonnegative gain versus each frozen policy; global fit needs >=0.5pp against both. If no rule, no held screen. Use actual champion as opponent in screen and strong; rival order balanced across every panel. All panels use natural dice.")
    state=json.loads(a.checkpoint.read_text()) if a.checkpoint.exists() else {"header":header}
    assert state["header"]==header
    ref=[("incumbent",incumbent)]
    report=dict(header)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),incumbent,graph)) as pool:
        def panel(k,cs):
            if k not in state:
                s,n,m=PANELS[k]
                state[k]=core.run(pool,cs,s,n,m,k+"_partial",a.checkpoint,state)
                save(a.checkpoint,state)
            return state[k]
        training=panel("fit",[("pilot",pilot),*ref])
        report["fit_pilot_vs_live"]=paired(training["pilot"],training["incumbent"])
        trials=candidates(training)
        rule=select(trials)
        report.update(fit=trials,selected=rule,candidate=None,
                      decision="reject: no robust public board split on fit")
        if rule:
            candidate={"architecture":ARCH,"router":rule,"members":[incumbent,pilot]}
            report["diagnostic_candidate"]=candidate
            def score(k,extra=False):
                data=panel(k,[("candidate",candidate),*ref]+([("pilot",pilot)] if extra else []))
                s,n,_=PANELS[k]
                stat=core.describe(data,s,n)
                stat.pop("results")
                report[k]=stat
                if extra:stat["vs_pilot"]=paired(data["candidate"],data["pilot"])
                print(k,stat["paired"],flush=True)
                clean=not any(x["unfinished"] for x in stat["summary"].values())
                return stat,clean
            scr,ok=score("screen",True)
            score("conservative")
            if not ok or scr["paired"]["gain"]<.015 or scr["vs_pilot"]["gain"]<=0:
                report["decision"]="reject: missed fresh screen or frozen-arm comparison"
            else:
                mir,ok=score("mirror")
                if not ok or mir["paired"]["ci95"][0]<=-.03:
                    report["decision"]="reject: mirror guardrail"
                else:
                    val,ok=score("strong")
                    if ok and val["paired"]["gain"]>=.02 and val["paired"]["ci95"][0]>0:
                        report.update(decision="promote",candidate=candidate)
                    else:
                        report["decision"]="reject: strong validation"
    raw={k:state[k] for k in PANELS if k in state}
    with a.raw.open("wb") as f,gzip.GzipFile(fileobj=f,mode="wb",mtime=0,filename="") as z:
        z.write((json.dumps(raw,sort_keys=True,separators=(",",":"))+"\n").encode())
    report["raw"]={"path":str(a.raw),"sha256":sha256(a.raw.read_bytes()).hexdigest()}
    save(a.output,report)
    print(report["decision"],report["selected"],flush=True)

if __name__=="__main__":main()
