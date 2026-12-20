"""Fit spend-or-wait ranks with witnessed future scoring flexibility as a target."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

import numpy as np

from simulator import Action, Game
from planning_certified_finish import advance
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_recent_pooled_economic_rank import dice, memory, sampled_future
import train_coverage_first_rank as core
import train_graph_proposal_strata as setup_ref
import train_graph_opening_state_mix_rank as prior
import train_menu_relative_rank as design

SEED=47947000
BOARDS=60
KEYS=design.KEYS
TAPES=design.TAPES
WINDOW=3
AUX=.25
MARGIN=.045
HEADS=("win","any","flex")
ARMS=("natural","alt","win","any","win_matched","any_matched","flex")


def route_mask(v):
    """Actual legal, immediately scoring alternatives in one post-roll view."""
    if v.phase!="main" or v.offer is not None:
        return 0
    p=v.seat
    a=v.actions
    kinds={m.kind for m in a}
    mask=int("city" in kinds)|2*int("settlement" in kinds)
    if "road" in kinds and v.road_award!=p and v.roads.count(p)>=4:
        root=core.initial(v)
        if any(advance(root,p,v.board,m).road_holder==p for m in a if m.kind=="road"):
            mask|=4
    if "knight" in kinds and v.army_award!=p:
        n=list(v.knights_played)
        n[p]+=1
        if Game.award(n,3,v.army_award)==p:
            mask|=8
    return mask


def jobs(fold):
    return [(SEED+2000*(fold=="hold")+i,i%6,p,s) for i in range(BOARDS)
            for p in range(4) for s in (False,True)]


def census(keys):
    r=prior.run_source((*keys,False))
    return {k:v for k,v in r.items() if k not in ("donor","opening")}


def branch(s,a,t,seat,turn):
    q=deepcopy(s,memory(s))
    g=q.game
    g.dice=dice(t^0x326D59)
    sampled_future(g,t^0x326D3A)
    g.validate(a)
    q.advance(a)
    last=turn
    samples=[]
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),g.turn,samples]
        b,v=q.decision()
        if (v.seat==seat and v.phase=="main" and v.offer is None
            and v.turn>last and len(samples)<WINDOW):
            samples.append([v.turn,route_mask(v)])
            last=v.turn
        q.advance(b.choose(v))
    raise ValueError("Unfinished terminal continuation")


def label(job):
    r,n=job
    p=r["position"]
    s=core.source(*(r[k] for k in KEYS))
    found={}
    for i in range(p["step"]+1):
        b,v=s.decision()
        guard=locked(b)
        a=b.choose(v)
        m={}
        if v.seat==r["seat"] and not guard and not locked(b):
            m=prior.menu(b,v,a,i,found)
            if i<p["step"]:
                for k,z in m.items():
                    if sum(q["stage"]==z["stage"] for q in found.values())<2:
                        found[k]=z
        if i<p["step"]:
            s.advance(a)
    if m.get(p["key"])!=p:
        raise ValueError("Actual source menu failed replay")
    choices=[Action(k,tuple(args)) for k,args in p["actions"]]
    t=design.tapes(r,n)
    return {**r,"position":{**p,"tapes":t,
            "rollouts":[[branch(s,a,k,r["seat"],p["turn"]) for a in choices] for k in t]}}


def outcomes(t):
    highest=max((mask.bit_count() for _,mask in t[2]),default=0)
    return t[0],int(highest>=1),int(highest>=2)


def fit(data):
    p=[r["position"] for r in data]
    x=np.asarray([q["x"] for q in p])
    d=np.asarray([[np.asarray(outcomes(b))-np.asarray(outcomes(a)) for a,b in q["rollouts"]] for q in p])
    y=d.mean(axis=1)
    scale=np.maximum(.15,np.sqrt(np.square(x).mean(axis=0)))
    u=x/scale
    lhs=u.T@u/len(u)+.65*np.eye(u.shape[1])
    w={k:np.linalg.solve(lhs,u.T@(y[:,0]+(AUX*y[:,j] if j else 0))/len(u)).tolist()
       for j,k in enumerate(HEADS)}
    return dict(scale=scale.tolist(),weights=w)


def metrics(data,m):
    out={}
    for strict in (False,True):
        p=[r["position"] for r in data if r["strict"]==strict]
        raw={k:[float(np.asarray(q["x"])/m["scale"]@m["weights"][k]) for q in p] for k in HEADS}
        selected={k:[u>=MARGIN for u in raw[k]] for k in HEADS}
        equal={k:set(sorted(range(len(p)),key=lambda i:(-raw[k][i],i))[:sum(selected["flex"])]) for k in HEADS[:2]}
        c=Counter()
        for i,q in enumerate(p):
            pick=(False,True,selected["win"][i],selected["any"][i],i in equal["win"],i in equal["any"],selected["flex"][i])
            c["menus"]+=1
            c["diff_from_any"]+=pick[-1]!=pick[-2]
            c["diff_from_win"]+=pick[-1]!=pick[-3]
            c["tapes"]+=len(q["tapes"])
            c["flex_discordance_menus"]+=any(outcomes(a)[2]!=outcomes(b)[2] for a,b in q["rollouts"])
            c["single_discordance_menus"]+=any(outcomes(a)[1]!=outcomes(b)[1] for a,b in q["rollouts"])
            for arm,z in zip(ARMS,pick,strict=True):
                c[arm+"_edits"]+=int(z)
                for j,row in enumerate(q["rollouts"]):
                    win,access,flex=outcomes(row[z])
                    c[arm]+=win
                    c[arm+"_access"]+=access
                    c[arm+"_flex"]+=flex
                    c[arm+"_unobserved"]+=not row[z][2]
                    c[arm+("_first" if j<len(q["rollouts"])//2 else "_second")]+=win-row[0][0]
        out[str(int(strict))]=dict(c)
    return out


def gate(m):
    return all(c["flex_discordance_menus"]>=4 and min(c["diff_from_any"],c["diff_from_win"])>=2
               and c["flex"]>=max(c[k] for k in ARMS[:-1])+2
               and min(c["flex_first"],c["flex_second"])>=0 for c in m.values())


def setup():
    init,pins=setup_ref.setup()
    pins["framework"]=pins.pop("job")
    pins["prior_menu"]=sha256(Path(prior.__file__).read_bytes()).hexdigest()
    pins["job"]=sha256(Path(__file__).read_bytes()).hexdigest()
    return init,pins


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    p=a.output
    init,pins=setup()
    report=dict(seed=SEED,boards=BOARDS,quota=design.QUOTA,tapes=TAPES,files={},coverage={},gate=False,
                pins=pins,base=check_output(["git","rev-parse","HEAD"],text=True).strip(),window=WINDOW,aux=AUX)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            rows=list(pool.map(census,jobs(fold),chunksize=2))
            report["files"][fold+"_census"]=core.write_raw(p.with_suffix(f".{fold}-census.json.gz"),rows)
            report["coverage"][fold]=design.coverage(rows)
            sel=design.select(rows,fold)
            print(fold,report["coverage"][fold],"selected",len(sel),flush=True)
            if not sel:
                report["decision"]=f"{fold}: insufficient legal stage coverage"
                break
            data=list(pool.map(label,((r,TAPES[fold]) for r in sel),chunksize=1))
            report["files"][fold+"_labels"]=core.write_raw(p.with_suffix(f".{fold}-labels.json.gz"),data)
            if fold=="fit":
                m=fit(data)
                mp=p.with_suffix(".model.json")
                save(mp,m)
                report["files"]["model"]=sha256(mp.read_bytes()).hexdigest()
            report[fold]=metrics(data,m)
            print(fold,report[fold],flush=True)
            if fold=="hold":
                report["gate"]=gate(report[fold])
                report["decision"]="Queue fresh 1008-game comparison" if report["gate"] else "No advancement from diagnostic"
        save(p,report)


if __name__=="__main__":
    main()
