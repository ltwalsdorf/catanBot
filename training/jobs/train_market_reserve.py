"""Fit a trade-income forecast and test a construction reserve activated by it."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import gzip,json
from hashlib import sha256
from pathlib import Path
from statistics import mean
from subprocess import check_output
import validate_strong as standard

from fit_dense_value import CONTROL,PIN
from planning_market_reserve import ARCH,Market,BASIC,FULL,GAIN,probability,policy
from planning_sequence_reserve import decision,options
from run import Simulation
from train_planning_v2 import paired,save
import train_discard_horizon as core

BAND=24747000
BOARDS=54
FIT=30
PANELS={"fit":(BAND+2000,54,"strong"),"strict_fit":(BAND+3000,30,"conservative"),
        "screen":(BAND+4000,108,"strong"),"conservative":(BAND+5000,36,"conservative"),
        "mirror":(BAND+6000,256,"mirror"),"strong":(BAND+7000,756,"strong")}


def init(*args):
    core.policy=policy
    core.init(*args)


def collect(job):
    i,p,strict=job
    seed=BAND+i
    s=Simulation(seed,core.seats_for(core._INCUMBENT,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    g=s.game
    market=Market(p)
    rows=[]; receipts=set(); last=-1
    for _ in range(20000):
        if g.winner is not None:break
        b,v=s.decision()
        focal=v.seat==p and v.phase=="main" and v.offer is None
        queued=focal and bool(b.cert_queue)
        try:a=b.choose(v)
        except KeyError as e:
            if e.args==(19,) and type(getattr(b,"bot",b)).__name__=="PpoBot":
                return dict(seed=seed,seat=p,censored=True,rows=[])
            raise
        if focal:
            assert market.turn==v.turn
            alters=decision(a,options(b,v,a,queued),2,GAIN)!=a
            if v.turn!=last or alters:
                rows.append([v.turn,market.features(v),alters])
                # Only one chronological anchor per turn for training; all
                # eligible altered menus retained for action-coverage checks.
                last=v.turn
        start=len(g.events);s.advance(a)
        events=g.events[start:]
        for e in events:
            if e.kind=="trade":
                q=e.data[0]
                if (int(q.maker==p)-int(q.target==p))*(sum(q.take)-sum(q.give))>0:
                    receipts.add(g.turn)
        market.observe(events)
    else:raise RuntimeError("unfinished training trace")
    return dict(seed=seed,seat=p,winner=g.winner,finish=g.turn,
        rows=[[t,x,ed, None if g.turn<t+8 else int(any(t<=q<t+8 for q in receipts))] for t,x,ed in rows])


def one_per_turn(rows):
    for game in rows:
        seen=set()
        for t,x,a,y in game["rows"]:
            if t in seen:continue
            seen.add(t)
            if y is not None:yield x,y


def learn(rows,n):
    data=[(x[:n],y) for x,y in rows]
    w=[0.]*n
    for _ in range(220):
        g=[0.]*n
        for x,y in data:
            e=probability(w,x)-y
            for k,t in enumerate(x):g[k]+=e*t
        for k in range(n):w[k]-=.5*(g[k]/len(data)+(.015*w[k] if k else 0))
    return w


def calibrate(raw):
    train=[r for key in ("ordinary","conservative") for r in raw[key] if r["seed"]<BAND+FIT]
    fit=list(one_per_turn(train))
    w=[learn(fit,n) for n in (BASIC,FULL)]
    held0={k:[r for r in v if r["seed"]>=BAND+FIT] for k,v in raw.items()}
    # State-only cutoff is matched on fit board actions ONLY, never held.
    cut=.32
    raw_train=[x for r in train for t,x,ed,y in r["rows"] if ed]
    counts=sum(probability(w[1],x)<=cut for x in raw_train)
    candidates={0.,1.,*(probability(w[0],x) for x in raw_train)}
    state_cut=min(candidates,key=lambda p:(abs(sum(probability(w[0],x)<=p for x in raw_train)-counts),p))
    rep={}
    for k,games in held0.items():
        rows=list(one_per_turn(games))
        c=Counter();boards=set()
        for game in games:
            for t,x,ed,y in game["rows"]:
                if not ed:continue
                a=probability(w[0],x)<=state_cut
                b=probability(w[1],x)<=cut
                c["edits_if_always_on"]+=1
                c["state_edits"]+=a;c["market_edits"]+=b
                c["market_only"]+=b and not a
                c["state_only"]+=a and not b
                if a!=b:boards.add(game["seed"])
        rep[k]=dict(examples=len(rows),positive=sum(y for _,y in rows),
                    brier=[mean((probability(z,x)-y)**2 for x,y in rows) for z in w],
                    actions=c,distinct_boards=len(boards))
    return w,state_cut,cut,rep,dict(n=len(fit),positives=sum(y for _,y in fit),matched_full=counts,
                              matched_state=sum(probability(w[0],x)<=state_cut for x in raw_train))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("pages","output","raw","checkpoint"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--workers",type=int,default=7);a=p.parse_args()
    f=a.pages/"models"/(CONTROL+".json")
    assert sha256(f.read_bytes()).hexdigest()==PIN
    incumbent=json.loads(f.read_text())
    roster={m["id"]:m for m in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    head=dict(experiment=228,incumbent=CONTROL,incumbent_sha256=PIN,
        revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        graph_sha256=sha256(graph).hexdigest(),ruleset="classic-knight-preroll-v1",
        panels=json.loads(json.dumps(PANELS)),pilot_seed=BAND,
        design="Fit ridge probability of actual focal premium receipt in next eight completed turns from current public progress and own hand count plus trailing public offer/receipt observations. No regime bit or actual hidden hand. Chronological labels censor short terminal horizons and use first menu per turn; case comparison retains every strong reserve edit. State-only ablation has same construction overlay and training-only edit-count matched cutoff. Market router activates Ch227 gain 5 when fitted premium probability <= .32; compare live, state-only and always-on. Pilot holds out board seeds from model fit; both markets need >=8 boards with a different edit and market inputs must reduce Brier error on both. Natural win-rate panels separate.")
    state=json.loads(a.checkpoint.read_text()) if a.checkpoint.exists() else {"header":head}
    assert state["header"]==head
    out=dict(head,candidate=None)
    ref=[("incumbent",incumbent)]
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),incumbent,graph)) as pool:
        if "forecast" not in state:
            state["forecast"]={}
            for k,q in (("ordinary",False),("conservative",True)):
                state["forecast"][k]=list(pool.map(collect,((i,p,q) for i in range(BOARDS) for p in range(4)),chunksize=2))
                print(k,sum(len(r["rows"]) for r in state["forecast"][k]),flush=True)
            save(a.checkpoint,state)
        w,c0,c1,di,tr=calibrate(state["forecast"])
        def cfg(w,c):return {**incumbent,"architecture":ARCH,"market_reserve":dict(weights=w,cut=c)}
        cand=cfg(w[1],c1);ab=cfg(w[0],c0);always=cfg(w[1],1.)
        out.update(learning=tr,forecast_held=di,diagnostic_candidate=cand,state_control=ab,
                   decision="reject: no stable market signal or distinct held activations")
        def panel(k,cs):
            if k not in state:
                s,n,m=PANELS[k]
                state[k]=core.run(pool,cs,s,n,m,k+"_partial",a.checkpoint,state)
                save(a.checkpoint,state)
            return state[k]
        if all(v["distinct_boards"]>=8 and v["brier"][1]<v["brier"][0] for v in di.values()):
            models=[("candidate",cand),("state",ab),("always",always),*ref]
            d={k:panel(k,models) for k in ("fit","strict_fit")}
            out["fit"]={k:{x:paired(v["candidate"],v[x]) for x in ("incumbent","state","always")} for k,v in d.items()}
            gains=[o["gain"] for row in out["fit"].values() for o in row.values()]
            unfinished=any(r[3] for v in d.values() for v1 in v.values() for r in v1)
            out["decision"]="reject: market routing did not beat all fit controls"
            if min(gains)>=0 and sum(gains)>0 and not unfinished:
                def score(k,controls=False):
                    s,n,_=PANELS[k]
                    d=panel(k,models if controls else [("candidate",cand),*ref])
                    t=core.describe(d,s,n);t.pop("results")
                    if controls:t["ablation"]={x:paired(d["candidate"],d[x]) for x in ("state","always")}
                    out[k]=t;print(k,t["paired"],flush=True)
                    return t,not any(y["unfinished"] for y in t["summary"].values())
                scr,ok=score("screen",True);score("conservative")
                out["decision"]="reject: held screen or ablation"
                if ok and scr["paired"]["gain"]>=.015 and min(v["gain"] for v in scr["ablation"].values())>0:
                    mir,ok=score("mirror");out["decision"]="reject: mirror guardrail"
                    if ok and mir["paired"]["ci95"][0]>-.03:
                        st,ok=score("strong")
                        out["decision"]="reject: strong validation"
                        if ok and st["paired"]["gain"]>=.02 and st["paired"]["ci95"][0]>0:
                            out.update(decision="promote",candidate=cand)
    with a.raw.open("wb") as f,gzip.GzipFile(fileobj=f,mode="wb",mtime=0,filename="") as z:
        z.write((json.dumps({k:v for k,v in state.items() if k!="header"},sort_keys=True,separators=(",",":"))+"\n").encode())
    out["raw"]=dict(path=str(a.raw),sha256=sha256(a.raw.read_bytes()).hexdigest())
    save(a.output,out);print(out["decision"],flush=True)
if __name__=="__main__":main()
