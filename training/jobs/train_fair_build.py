"""Fit a conditional, actual-site trade guard versus own benefit only and the live bot."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from fit_dense_value import CONTROL,PIN
from planning_fair_build import ARCH,CAPS,context,risk,policy
from run import Simulation
import train_discard_horizon as core
from train_planning_v2 import paired,save
import validate_strong as standard

BAND=24347000
PANELS={"fit":(BAND+2000,60,"strong"),"strict_fit":(BAND+3000,36,"conservative"),
        "screen":(BAND+4000,108,"strong"),"conservative":(BAND+5000,36,"conservative"),
        "mirror":(BAND+6000,256,"mirror"),"strong":(BAND+7000,756,"strong")}


def init(*args):
    core.policy=policy
    core.init(*args)


def pilot(job):
    i,p,strict=job
    seed=BAND+i
    s=Simulation(seed,core.seats_for(core._INCUMBENT,seed,p,standard.ORDERS[i%6],strict),
                 resource_observers=True)
    g=s.game
    cases=[]
    for _ in range(20000):
        if g.winner is not None:break
        b,v=s.decision()
        queue=v.seat==p and bool(b.cert_queue)
        try:
            a=b.choose(v)
        except KeyError as ex:
            if ex.args!=(19,) or type(getattr(b,"bot",b)).__name__!="PpoBot":raise
            return dict(seed=seed,seat=p,censored=True,cases=[])
        if v.seat==p:
            k=context(v,a,queue or b.last_certificate or b.last_winning_quote)
            if k:
                r=risk(b,v)
                cases.append([v.turn,a.kind,k,r,v.offer.maker,v.offer.give,v.offer.take])
        s.advance(a)
    else:raise RuntimeError("unfinished pilot source")
    return dict(seed=seed,seat=p,winner=g.winner,cases=cases)


def exposure(rows,cap):
    add=[r for r in rows if any(x[3] is not None and x[3]<=cap for x in r["cases"])]
    veto=[r for r in rows if any(x[3] is None or x[3]>cap for x in r["cases"])]
    return {"add_games":len(add),"add_boards":len({r["seed"] for r in add}),
            "veto_games":len(veto),"veto_boards":len({r["seed"] for r in veto})}


def arm(cap):
    return {**core._INCUMBENT,"architecture":ARCH,"fair_build_cap":cap}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("pages","output","raw","checkpoint"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    f=a.pages/"models"/(CONTROL+".json")
    assert sha256(f.read_bytes()).hexdigest()==PIN
    incumbent=json.loads(f.read_text())
    roster={m["id"]:m for m in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    head=dict(experiment=224,incumbent=CONTROL,incumbent_sha256=PIN,
        revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        graph_sha256=sha256(graph).hexdigest(),ruleset="classic-knight-preroll-v1",
        caps=list(CAPS),panels=json.loads(json.dumps(PANELS)),pilot_seed=BAND,
        design="Only override off-turn affordable 1:1 reject/counter from the active rival to accept when the exact exchange strictly enlarges own funded legal city/settlement types; preserve all owned funded options and guard near-win and proof states. Price conditional active-maker probability of newly funding a legal point build, given ability to pay the exact quoted bundle. Own-only matched arm changes all qualifying menus. Pilot requires at least eight independent boards each adding acceptance vs live and vetoing acceptance vs own-only in both markets. Fit must have nonnegative paired wins vs both controls in each market and positive combined gain. Formal panels untouched and natural dice.")
    state=json.loads(a.checkpoint.read_text()) if a.checkpoint.exists() else {"header":head}
    assert state["header"]==head
    ref=[("incumbent",incumbent)]
    out=dict(head,candidate=None)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),incumbent,graph)) as pool:
        if "pilot" not in state:
            state["pilot"]={}
            for k,strict in (("ordinary",False),("conservative",True)):
                state["pilot"][k]=list(pool.map(pilot,((i,p,strict) for i in range(48) for p in range(4)),chunksize=2))
                print(k,sum(len(r["cases"]) for r in state["pilot"][k]),flush=True)
            save(a.checkpoint,state)
        pilot_rows=state["pilot"]
        out["opportunities"]={k:dict(cases=sum(len(r["cases"]) for r in rows),
            distinct_games=sum(bool(r["cases"]) for r in rows),censored=sum(r.get("censored",False) for r in rows),
            caps={str(c):exposure(rows,c) for c in CAPS}) for k,rows in pilot_rows.items()}
        adequate=[c for c in CAPS if all(min(z["caps"][str(c)]["add_boards"],
                     z["caps"][str(c)]["veto_boards"])>=8 for z in out["opportunities"].values())]
        def cfg(cap):return {**incumbent,"architecture":ARCH,"fair_build_cap":cap}
        out["diagnostic_candidate"]=cfg(adequate[0] if adequate else .25)
        def panel(k,cs):
            if k not in state:
                s,n,m=PANELS[k]
                state[k]=core.run(pool,cs,s,n,m,k+"_partial",a.checkpoint,state)
                save(a.checkpoint,state)
            return state[k]
        out["decision"]="reject: pilot coverage did not support a matched risk guard"
        if adequate:
            cs=[(str(c),cfg(c)) for c in adequate]+[("own_only",cfg(1)),*ref]
            fit={k:panel(k,cs) for k in ("fit","strict_fit")}
            out["fit"]={str(c):{k:{"live":paired(d[str(c)],d["incumbent"]),
                "own_only":paired(d[str(c)],d["own_only"]),
                "unfinished":sum(x[3] for h in (str(c),"incumbent","own_only") for x in d[h])}
                for k,d in fit.items()} for c in adequate}
            elig={}
            for c in adequate:
                a0=list(out["fit"][str(c)].values())
                gs=[x[k]["gain"] for x in a0 for k in ("live","own_only")]
                if min(gs)>=0 and sum(gs)>0 and not any(x["unfinished"] for x in a0):
                    elig[c]=sum(gs)
            out["decision"]="reject: no fit improvement versus both controls"
            if elig:
                cap=max(elig,key=lambda c:(elig[c],-c))
                candidate=cfg(cap)
                out.update(selected=cap,diagnostic_candidate=candidate)
                def score(k,own=False):
                    s,n,_=PANELS[k]
                    data=panel(k,[("candidate",candidate),*ref]+([("own_only",cfg(1))] if own else []))
                    r=core.describe(data,s,n)
                    r.pop("results")
                    if own:r["vs_own_only"]=paired(data["candidate"],data["own_only"])
                    out[k]=r
                    return r,not any(x["unfinished"] for x in r["summary"].values())
                sc,ok=score("screen",True)
                score("conservative")
                out["decision"]="reject: fresh screen or matched control"
                if ok and sc["paired"]["gain"]>=.015 and sc["vs_own_only"]["gain"]>0:
                    mir,ok=score("mirror")
                    out["decision"]="reject: mirror guardrail"
                    if ok and mir["paired"]["ci95"][0]>-.03:
                        st,ok=score("strong")
                        out["decision"]="reject: strong validation"
                        if ok and st["paired"]["gain"]>=.02 and st["paired"]["ci95"][0]>0:
                            out.update(decision="promote",candidate=candidate)
    with a.raw.open("wb") as f,gzip.GzipFile(fileobj=f,mode="wb",mtime=0,filename="") as z:
        z.write((json.dumps({k:v for k,v in state.items() if k!="header"},sort_keys=True,separators=(",",":"))+"\n").encode())
    out["raw"]={"path":str(a.raw),"sha256":sha256(a.raw.read_bytes()).hexdigest()}
    save(a.output,out)
    print(out["decision"],flush=True)

if __name__=="__main__":main()
