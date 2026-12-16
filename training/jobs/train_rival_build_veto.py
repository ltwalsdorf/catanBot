"""Fit a build-risk veto against a public-only activation-matched control."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from fit_dense_value import CONTROL,PIN
from planning_rival_build_veto import ARCH,THRESHOLDS,case,policy
from run import Simulation
import train_discard_horizon as core
from train_planning_v2 import paired,save
import validate_strong as standard

BAND=24447000
PANELS={"fit":(BAND+2000,60,"strong"),"strict_fit":(BAND+3000,36,"conservative"),
        "screen":(BAND+4000,108,"strong"),"conservative":(BAND+5000,36,"conservative"),
        "mirror":(BAND+6000,256,"mirror"),"strong":(BAND+7000,756,"strong")}
SOURCE="experiments/challengers/224/challenger-224-fair-risk.json"
W=None

def init(root,incumbent,graph,w):
    global W
    W=w
    core.policy=policy
    core.init(root,incumbent,graph)


def census(job):
    i,p,strict=job
    seed=BAND+i
    s=Simulation(seed,core.seats_for(core._INCUMBENT,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    g=s.game
    rows=[]
    for _ in range(20000):
        if g.winner is not None:break
        b,v=s.decision()
        queued=v.seat==p and bool(b.cert_queue)
        try:a=b.choose(v)
        except KeyError as ex:
            if ex.args==(19,) and type(getattr(b,"bot",b)).__name__=="PpoBot":
                return dict(seed=seed,seat=p,censored=True,rows=[])
            raise
        if v.seat==p and (s0:=case(b,v,a,queued,W)) is not None:
            rows.append(dict(turn=g.turn,scores=s0,maker=g.offer.maker,offer=g.offer,start=len(g.events),
                             active_until=(g.turn+1)%4,focal_next=g.turn+(p-g.active)%4))
        s.advance(a)
    else:raise RuntimeError("unfinished census")
    trace=[]
    event_turns=[]
    turn=0
    for e in g.events:
        if e.kind=="turn":turn+=1
        event_turns.append(turn)
    for r in rows:
        # Exact next action is confirm/cancel for the original terms.
        k=r.pop("start")
        q=r.pop("offer")
        r.pop("active_until")
        actual=next((e for e in g.events[k:] if e.kind in ("trade","cancel","turn")),None)
        traded=bool(actual and actual.kind=="trade" and actual.data[0]==q)
        def builds(seat,t):
            return [e.data[1] for e,at in zip(g.events[k:],event_turns[k:]) if
                at==t and e.kind=="build" and e.data[0]==seat and e.data[1] in ("city","settlement") and any(e.data[3])]
        trace.append(dict(r,confirmed=traded,rival_paid=builds(q.maker,r["turn"]),
                          own_paid=builds(p,r["focal_next"]),own_window_reached=g.turn>=r["focal_next"]))
    return dict(seed=seed,seat=p,winner=g.winner,rows=trace)


def match(raw,cut):
    rows={k:[(g["seed"],g["seat"],x) for g in gs for x in g["rows"]] for k,gs in raw.items()}
    target={k:sum(x["scores"][0] is not None and x["scores"][0]>=cut for _,_,x in z) for k,z in rows.items()}
    opts={25.,*(x["scores"][1] for z in rows.values() for _,_,x in z)}
    def count(k,t):return sum(x["scores"][1]>=t for _,_,x in rows[k])
    cutoff=min(opts,key=lambda t:(sum(abs(count(k,t)-n)/max(1,n) for k,n in target.items()),-t))
    result={}
    for k,z in rows.items():
        both=Counter();boards=set();distinct=set()
        for seed,p,x in z:
            a=x["scores"][0] is not None and x["scores"][0]>=cut
            b=x["scores"][1]>=cutoff
            both["menus"]+=1
            both["posterior_edits"]+=a
            both["public_edits"]+=b
            both["posterior_only"]+=a and not b
            both["public_only"]+=b and not a
            both["posterior_confirmed"]+=a and x["confirmed"]
            both["posterior_confirmed_rival_paid"]+=a and x["confirmed"] and bool(x["rival_paid"])
            both["posterior_confirmed_own_paid"]+=a and x["confirmed"] and bool(x["own_paid"])
            both["public_confirmed"]+=b and x["confirmed"]
            both["public_confirmed_rival_paid"]+=b and x["confirmed"] and bool(x["rival_paid"])
            both["public_confirmed_own_paid"]+=b and x["confirmed"] and bool(x["own_paid"])

            if a!=b:
                boards.add(seed)
                distinct.add((seed,p))
        result[k]=dict(counts=both,different_games=len(distinct),different_boards=len(boards))
    good=all(z["different_boards"]>=8 and z["counts"]["posterior_edits"]>=12 and
             abs(z["counts"]["posterior_edits"]-z["counts"]["public_edits"])<=
             max(4,.25*z["counts"]["posterior_edits"]) for z in result.values())
    return dict(posterior_cut=cut,public_cut=cutoff,markets=result,qualified=good)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("pages","output","raw","checkpoint"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=7);a=p.parse_args()
    f=a.pages/"models"/(CONTROL+".json")
    assert sha256(f.read_bytes()).hexdigest()==PIN
    incumbent=json.loads(f.read_text())
    roster={m["id"]:m for m in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    w=json.loads(Path(SOURCE).read_text())["weights"]["public_only"]
    H=dict(experiment=225,incumbent=CONTROL,incumbent_sha256=PIN,public_weights=w,
        revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        graph_sha256=sha256(graph).hexdigest(),ruleset="classic-knight-preroll-v1",
        thresholds=list(THRESHOLDS),panels=json.loads(json.dumps(PANELS)),pilot_seed=BAND,
        design="Reject a planned off-turn fair accept with strong risk of enabling the active rival to fund a legal city/settlement, but not when it immediately adds one's own funded point recipe or threatens a focal finishing line. Risk score credits own near-term distance and dev buy, discounts trailing rivals, protects proof actions. Same policy for public-only control, replacing posterior with the Ch224 training-only public head and fitting activation cut on Ch225 fresh pilot. Need >=12 posterior edits, >=8 different-action boards each market and approximate matched activation. Natural pilot follows exact terms through confirm/cancel and records actual rival same-turn and focal next-turn point builds; these descriptive labels do not enter either policy. No held data reused for selection.")
    state=json.loads(a.checkpoint.read_text()) if a.checkpoint.exists() else {"header":H}
    assert state["header"]==H
    out=dict(H,candidate=None)
    def cfg(mode,cut):return {**incumbent,"architecture":ARCH,"veto":dict(mode=mode,cut=cut,public_weights=w)}
    ref=[("incumbent",incumbent)]
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),incumbent,graph,w)) as pool:
        if "pilot" not in state:
            state["pilot"]={}
            for name,strict in (("ordinary",False),("conservative",True)):
                state["pilot"][name]=list(pool.map(census,((i,p,strict) for i in range(48) for p in range(4)),chunksize=2))
                print(name,sum(len(r["rows"]) for r in state["pilot"][name]),flush=True)
            save(a.checkpoint,state)
        matches=[match(state["pilot"],c) for c in THRESHOLDS]
        fit=[m for m in matches if m["qualified"]]
        out.update(matches=matches,diagnostic_candidate=cfg(0,.45),
                   census_censored={k:sum(g.get("censored",False) for g in v) for k,v in state["pilot"].items()},
                   decision="reject: insufficient matched pilot exposure")
        def panel(k,cs):
            if k not in state:
                s,n,m=PANELS[k]
                state[k]=core.run(pool,cs,s,n,m,k+"_partial",a.checkpoint,state)
                save(a.checkpoint,state)
            return state[k]
        if fit:
            arms=[(f'{m["posterior_cut"]}:{mode}',cfg(mode,m[k])) for m in fit for mode,k in enumerate(("posterior_cut","public_cut"))]
            sampled={k:panel(k,[*arms,*ref]) for k in ("fit","strict_fit")}
            results={};eligible=[]
            for m in fit:
                c=m["posterior_cut"]
                m1=m["public_cut"]
                rows={k:[paired(v[f"{c}:0"],v["incumbent"]),paired(v[f"{c}:0"],v[f"{c}:1"])]
                      for k,v in sampled.items()}
                results[str(c)]=rows
                gains=[x["gain"] for pair in rows.values() for x in pair]
                q=sum(r[3] for v in sampled.values() for k in (f"{c}:0",f"{c}:1","incumbent") for r in v[k])
                if not q and min(gains)>=0 and sum(gains)>0:
                    eligible.append((sum(gains),c,m1))
            out.update(fit=results,decision="reject: no robust fit advantage over both controls")
            if eligible:
                _,c,m1=max(eligible)
                cand=cfg(0,c)
                out.update(selected=c,diagnostic_candidate=cand)
                def score(k,control=False):
                    s,n,_=PANELS[k]
                    v=panel(k,[("candidate",cand),*ref]+([("public",cfg(1,m1))] if control else []))
                    t=core.describe(v,s,n)
                    t.pop("results")
                    if control:t["vs_public"]=paired(v["candidate"],v["public"])
                    out[k]=t
                    print(k,t["paired"],flush=True)
                    return t,not any(x["unfinished"] for x in t["summary"].values())
                sc,ok=score("screen",True)
                score("conservative")
                out["decision"]="reject: missed fresh screen or matched control"
                if ok and sc["paired"]["gain"]>=.015 and sc["vs_public"]["gain"]>0:
                    mir,ok=score("mirror")
                    out["decision"]="reject: mirror guardrail"
                    if ok and mir["paired"]["ci95"][0]>-.03:
                        st,ok=score("strong")
                        out["decision"]="reject: strong validation"
                        if ok and st["paired"]["gain"]>=.02 and st["paired"]["ci95"][0]>0:
                            out.update(decision="promote",candidate=cand)
    with a.raw.open("wb") as f,gzip.GzipFile(fileobj=f,mode="wb",filename="",mtime=0) as z:
        z.write((json.dumps({k:v for k,v in state.items() if k!="header"},sort_keys=True,separators=(",",":"))+"\n").encode())
    out["raw"]=dict(path=str(a.raw),sha256=sha256(a.raw.read_bytes()).hexdigest())
    save(a.output,out);print(out["decision"],flush=True)
if __name__=="__main__":main()
