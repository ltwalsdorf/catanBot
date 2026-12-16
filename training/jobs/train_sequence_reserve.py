"""Train executable construction sequences against frozen geometry."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip,json
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

from fit_dense_value import CONTROL,PIN
from planning_sequence_reserve import ARCH,GAINS,options,decision,policy
from run import Simulation
from train_planning_v2 import paired,save
import train_discard_horizon as core
import validate_strong as standard

BAND=24648000
PANELS={"fit":(BAND+2000,54,"strong"),"strict_fit":(BAND+3000,30,"conservative"),
        "screen":(BAND+4000,108,"strong"),"conservative":(BAND+5000,36,"conservative"),
        "mirror":(BAND+6000,256,"mirror"),"strong":(BAND+7000,756,"strong")}

def init(*a):
    core.policy=policy
    core.init(*a)


def probe(job):
    i,p,strict=job
    seed=BAND+i
    s=Simulation(seed,core.seats_for(core._INCUMBENT,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    g=s.game
    c=Counter()
    rows=[]
    for _ in range(20000):
        if g.winner is not None:break
        b,v=s.decision()
        f=v.seat==p
        prior=f and bool(b.cert_queue)
        try:a=b.choose(v)
        except KeyError as e:
            if e.args==(19,) and type(getattr(b,"bot",b)).__name__=="PpoBot":
                return dict(seed=seed,seat=p,censored=True,counts={},rows=[])
            raise
        if f:
            m=options(b,v,a,prior)
            if m:
                choices={str(x):[[z.kind,z.args] for j in (1,2) if (z:=decision(a,m,j,x))] for x in GAINS}
                rows.append(dict(turn=v.turn,choices=choices,base=[a.kind,a.args],
                                 options=[[z.kind,z.args,r,d] for z,r,d in m]))
        s.advance(a)
    else:raise RuntimeError("unfinished source game")
    return dict(seed=seed,seat=p,counts=c,rows=rows,winner=g.winner)


def coverage(rows,floor):
    c=Counter()
    distinct=set();boards=set();directions=Counter()
    for r in rows:
        for x in r["rows"]:
            a,b=x["choices"][str(floor)]
            live=x["base"]
            c["menus"]+=1
            c["static_edits"]+=a!=live
            c["forecast_edits"]+=b!=live
            if b!=live and b!=a:
                c["unique_forecast_changes"]+=1
                directions[live[0]+"->"+b[0]]+=1
                distinct.add((r["seed"],r["seat"]));boards.add(r["seed"])
    return dict(counts=c,games=len(distinct),boards=len(boards),directions=directions)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("pages","output","raw","checkpoint"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--workers",type=int,default=7);a=p.parse_args()
    f=a.pages/"models"/(CONTROL+".json")
    assert sha256(f.read_bytes()).hexdigest()==PIN
    incumbent=json.loads(f.read_text())
    roster={m["id"]:m for m in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    head=dict(experiment=227,incumbent=CONTROL,incumbent_sha256=PIN,
        revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        graph_sha256=sha256(graph).hexdigest(),ruleset="classic-knight-preroll-v1",
        panels=json.loads(json.dumps(PANELS)),pilot_seed=BAND,floors=list(GAINS),
        design="Score point-build project reserves after close legal bank, end or paid construction options. The full head adds ordered road-to-new-settlement and mixed city/settlement piece recycling; the static control retains same initial two-structure recipes. Both use the exact same combined costs (cards not reused), fixed current-roll payout and the same immediate- and four-roll expected shortage scores, and protect immediately higher paid points, awards and proofs. Forecast labels use frozen board, bank and robber and do not assert actual future actions. Need >=12 unique seat-games and >=8 boards in both markets before fitting; all full games use normal dice and rotate seats.")

    state=json.loads(a.checkpoint.read_text()) if a.checkpoint.exists() else {"header":head}
    assert state["header"]==head
    def cfg(m,x):return {**incumbent,"architecture":ARCH,"sequence_reserve":dict(mode=m,gain=x)}
    out=dict(head,candidate=None,diagnostic_candidate=cfg(2,2.4))
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),incumbent,graph)) as pool:
        if "pilot" not in state:
            state["pilot"]={}
            for name,b in (("ordinary",False),("conservative",True)):
                state["pilot"][name]=list(pool.map(probe,((i,p,b) for i in range(48) for p in range(4)),chunksize=2))
                print(name,sum(len(r["rows"]) for r in state["pilot"][name]),flush=True)
            save(a.checkpoint,state)
        rows=state["pilot"]
        cov={str(x):{k:coverage(v,x) for k,v in rows.items()} for x in GAINS}
        fit=[x for x in GAINS if all(m["boards"]>=8 and m["games"]>=12 for m in cov[str(x)].values())]
        out.update(coverage=cov,
            pilot_source={k:dict(source_games=len(v),
                censored=sum(r.get("censored",False) for r in v)) for k,v in rows.items()},
            decision="reject: insufficient unique sequence-reserve changes")
        def panel(k,cs):
            if k not in state:
                s,n,m=PANELS[k]
                state[k]=core.run(pool,cs,s,n,m,k+"_partial",a.checkpoint,state)
                save(a.checkpoint,state)
            return state[k]
        ref=[("incumbent",incumbent)]
        if fit:
            arms=[(f"{x}:{m}",cfg(m,x)) for x in fit for m in (1,2)]
            panels={k:panel(k,[*arms,*ref]) for k in ("fit","strict_fit")}
            results={};select=[]
            for x in fit:
                stats={k:[paired(v[f"{x}:2"],v["incumbent"]),paired(v[f"{x}:2"],v[f"{x}:1"])] for k,v in panels.items()}
                results[str(x)]=stats
                gains=[r["gain"] for vals in stats.values() for r in vals]
                if min(gains)>=0 and sum(gains)>0 and not any(r[3] for v in panels.values()
                        for k in (f"{x}:2",f"{x}:1","incumbent") for r in v[k]):
                    select.append((sum(gains),x))
            out.update(fit=results,decision="reject: no gain against both fit references")
            if select:
                _,x=max(select)
                cand=cfg(2,x)
                out.update(selected=x,diagnostic_candidate=cand)
                def score(k,ctl=False):
                    d=panel(k,[("candidate",cand),*ref]+([("static",cfg(1,x))] if ctl else []))
                    s,n,_=PANELS[k]
                    r=core.describe(d,s,n);r.pop("results")
                    if ctl:r["vs_static"]=paired(d["candidate"],d["static"])
                    out[k]=r;print(k,r["paired"],flush=True)
                    return r,not any(a["unfinished"] for a in r["summary"].values())
                v,ok=score("screen",True)
                score("conservative")
                out["decision"]="reject: fresh screen or static comparator"
                if ok and v["paired"]["gain"]>=.015 and v["vs_static"]["gain"]>0:
                    m,ok=score("mirror")
                    out["decision"]="reject: mirror guardrail"
                    if ok and m["paired"]["ci95"][0]>-.03:
                        v,ok=score("strong");out["decision"]="reject: strong validation"
                        if ok and v["paired"]["gain"]>=.02 and v["paired"]["ci95"][0]>0:
                            out.update(decision="promote",candidate=cand)
    with a.raw.open("wb") as f,gzip.GzipFile(fileobj=f,mode="wb",mtime=0,filename="") as z:
        z.write((json.dumps({k:v for k,v in state.items() if k!="header"},sort_keys=True,separators=(",",":"))+"\n").encode())
    out["raw"]=dict(path=str(a.raw),sha256=sha256(a.raw.read_bytes()).hexdigest())
    save(a.output,out);print(out["decision"],flush=True)
if __name__=="__main__":main()
