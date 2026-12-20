"""Buy-versus-wait value with two actual near-term score horizons."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

import numpy as np
from simulator import Action,COSTS
from planning_economy_beam import access
from planning_v2 import production
from train_expert_disagreement import locked
from train_recent_pooled_economic_rank import memory,dice,sampled_future
from train_planning_v2 import save
import train_coverage_first_rank as core
import train_graph_proposal_strata as framework

SEED=48847000
BOARDS=60
KEYS=("seed","order","seat","strict")
TAPES=8
CAP=14
FLOOR=10
RIDGE=1.5
MARGIN=.025
ARMS=("terminal","own","race")


def capture(bot,v,a,step):
    if (v.phase!="main" or v.offer or a.kind not in ("buy","end") or
        not 3<=v.scores[v.seat]<=7 or max(v.scores)>=9 or
        any(m.kind in ("city","settlement") for m in v.actions)):
        return None
    alt=Action("buy" if a.kind=="end" else "end")
    if alt not in v.actions:
        return None
    s,t=bot.score(v,a),bot.score(v,alt)
    if max(s,t)>=100:
        return None
    seat=v.seat
    rivals=[v.scores[p] for p in range(4) if p!=seat]
    pr=production(v.board,v.buildings,v.robber)[seat]
    opts=access(v.buildings,v.roads,seat)
    dist=[sum(max(0,c-h) for c,h in zip(COSTS[k],v.hand,strict=True))
          for k in ("city","settlement")]
    x=[1.,float(a.kind=="buy"),v.turn/80,v.scores[seat]/8,max(rivals)/8,sum(v.hand)/12,
       sum(pr),len(opts)/8,*[min(5,z)/5 for z in dist],len(v.development)/5,
       sum(k=="knight" and turn<v.turn for k,turn in v.development)/4,
       min(10,v.development_remaining)/10,max(-2.,min(2.,(t-s)/6))]
    return dict(step=step,turn=v.turn,actions=[a.kind,alt.kind],x=x)


def keys(fold):
    start=SEED+2000*(fold=="hold")
    return [(start+i,i%6,p,s) for i in range(BOARDS) for p in range(4) for s in (False,True)]


def trace(keys):
    sim=core.source(*keys)
    for i in range(20000):
        if sim.game.winner is not None:
            return None,None
        b,v=sim.decision()
        was=locked(b)
        a=b.choose(v)
        if v.seat==keys[2] and not was and not locked(b):
            p=capture(b,v,a,i)
            if p:
                return p,sim
        sim.advance(a)
    raise RuntimeError("Unfinished natural source")


def census(k):
    p,_=trace(k)
    return {**dict(zip(KEYS,k,strict=True)),"position":p}


def select(rows):
    out=[]
    for strict in (False,True):
        eligible=[r for r in rows if r["strict"]==strict and r["position"]]
        if len({r["seed"] for r in eligible})<FLOOR:
            return []
        seen=set()
        kinds=Counter()
        for _ in range(min(CAP,len({r["seed"] for r in eligible}))):
            r=min((r for r in eligible if r["seed"] not in seen),
                  key=lambda r:(kinds[r["position"]["actions"][0]], r["seed"],r["seat"]))
            seen.add(r["seed"])
            kinds[r["position"]["actions"][0]]+=1
            out.append(r)
    return out


def branch(sim,a,key,seat):
    s=deepcopy(sim,memory(sim))
    g=s.game
    g.dice=dice(key^0x326D59)
    sampled_future(g,key^0x326D3A)
    start=g.turn
    scores=[g.score(p) for p in range(4)]
    snapshots=[]
    def score_delta():
        d=[g.score(p)-scores[p] for p in range(4)]
        return [d[seat],d[seat]-max(d[p] for p in range(4) if p!=seat)]
    s.advance(a)
    for _ in range(20000):
        while len(snapshots)<2 and (g.turn>start+4*(len(snapshots)+1) or g.winner is not None):
            snapshots.append(score_delta())
        if g.winner is not None:
            return [int(g.winner==seat),g.turn,snapshots]
        bot,v=s.decision()
        s.advance(bot.choose(v))
    raise ValueError("Unfinished branch")


def label(r):
    p,s=trace(tuple(r[k] for k in KEYS))
    if p!=r["position"]:
        raise ValueError("Source literal pair does not replay")
    ids=[r["seed"]*4096+r["seat"]*128+int(r["strict"])*64+i for i in range(TAPES)]
    return dict(row=r,tapes=ids,outcomes=[[branch(s,Action(a),t,r["seat"]) for a in p["actions"]] for t in ids])


def signal(a,b,arm):
    w=b[0]-a[0]
    if arm=="terminal":
        return w
    i=int(arm=="race")
    delta=[q[i]-p[i] for p,q in zip(a[2],b[2],strict=True)]
    # Bounded, fixed coefficients. Final policy is judged only on game wins.
    return w + .18*max(-1.,min(1.,(2*delta[0]+delta[1])/3))


def fit(rows):
    x=np.asarray([z["row"]["position"]["x"] for z in rows])
    st=np.maximum(.15,np.sqrt(np.mean(x*x,axis=0)))
    u=x/st
    A=u.T@u+RIDGE*np.eye(u.shape[1])
    heads={}
    for k in ARMS:
        y=np.asarray([np.mean([signal(a,b,k) for a,b in z["outcomes"]]) for z in rows])
        heads[k]=np.linalg.solve(A,u.T@y).tolist()
    return dict(scale=st.tolist(),heads=heads)


def measure(rows,m):
    out={}
    for strict in (False,True):
        rr=[z for z in rows if z["row"]["strict"]==strict]
        q=np.asarray([z["row"]["position"]["x"] for z in rr])/m["scale"]
        raw={k:q@m["heads"][k] for k in ARMS}
        chosen={k:set(np.flatnonzero(v>=MARGIN)) for k,v in raw.items()}
        for k in ("own","race"):
            chosen[k+"_matched"]=set(np.argsort(-raw["terminal"],kind="stable")[:len(chosen[k])])
        chosen.update(natural=set(),alternate=set(range(len(rr))))
        c=Counter()
        for i,z in enumerate(rr):
            c["menus"]+=1
            c["tapes"]+=len(z["outcomes"])
            c[z["row"]["position"]["actions"][0]+"_natural"]+=1
            for k,selected in chosen.items():
                c[k+"_edits"]+=i in selected
                c[k+"_wins"]+=sum(p[i in selected][0] for p in z["outcomes"])
        for k in ("own","race"):
            c[k+"_disagrees"]=len(chosen[k]^chosen[k+"_matched"])
        out[str(int(strict))]=dict(c)
    return out


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    p=a.output
    init,pins=framework.setup()
    d=dict(seed=SEED,base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
           pins=pins,job=sha256(Path(__file__).read_bytes()).hexdigest(),coverage={},files={})
    with ProcessPoolExecutor(7,initializer=core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            c=list(pool.map(census,keys(fold),chunksize=2))
            d["files"][fold+"_census"]=core.write_raw(p.with_suffix(f".{fold}-census.json.gz"),c)
            d["coverage"][fold]={str(int(s)):len({r["seed"] for r in c if r["strict"]==s and r["position"]})
                                 for s in (False,True)}
            print(fold,d["coverage"][fold],flush=True)
            sel=select(c)
            if not sel:
                break
            rows=list(pool.map(label,sel))
            d["files"][fold+"_labels"]=core.write_raw(p.with_suffix(f".{fold}-labels.json.gz"),rows)
            if fold=="fit":
                m=fit(rows)
                f=p.with_suffix(".model.json")
                save(f,m)
                d["files"]["model"]=sha256(f.read_bytes()).hexdigest()
            d[fold]=measure(rows,m)
            print(d[fold],flush=True)
    save(p,d)


if __name__=="__main__":
    main()
