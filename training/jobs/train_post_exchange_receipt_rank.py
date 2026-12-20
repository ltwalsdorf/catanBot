"""Rank an actually different spend-or-reserve action just after a natural exchange."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

import numpy as np

from simulator import Action, COSTS
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_coverage_first_rank as core
import train_graph_proposal_strata as setup_ref
import train_menu_relative_rank as design

SEED=47747000
BOARDS=84
KEYS=design.KEYS
TAPES=design.TAPES
KINDS=("road","buy","end")
ARMS=("natural","alternate","bare","matched","receipt")
MARGIN=.045


def exchange(v,a,step):
    if a.kind!="bank":
        return None
    give,take=a.args
    return dict(step=step,turn=v.turn,seat=v.seat,give=give,take=take,
                rate=core.bank_rate(v.board.ports,v.buildings,v.seat,give),before=list(v.hand))


def uses(a,record):
    """True if the exact receipt was required for this ordinary paid action."""
    take=record["take"]
    return a.kind in ("road","buy") and COSTS[a.kind][take]>record["before"][take]


def menu(bot,v,a,i,seen,last):
    p=v.seat
    vp=v.scores[p]
    if (not last or last["step"]!=i-1 or last["seat"]!=p or last["turn"]!=v.turn
        or v.phase!="main" or v.offer is not None or max(v.scores)>=9 or not 4<=vp<=7
        or a not in v.actions or a.kind not in KINDS
        or any(z.kind in ("settlement","city") for z in v.actions)):
        return {}
    give,take=last["give"],last["take"]
    expected=last["before"].copy()
    expected[give]-=last["rate"]
    expected[take]+=1
    if tuple(expected)!=tuple(v.hand):
        raise ValueError("Maritime receipt failed hand reconstruction")
    u=uses(a,last)
    st=design.STAGES[int(vp>=6)]
    k=st+":"+("spend>reserve" if u else "reserve>spend")
    if k in seen:
        return {}
    root=core.initial(v)
    parts=core.signature(v,a,root)
    if parts[0]>=10 or bot.score(v,a)>=100:
        return {}
    opts=[]
    for m in v.actions:
        if m.kind not in KINDS or m==a or uses(m,last)==u:
            continue
        val=bot.score(v,m)
        if not bot.score(v,a)-8<=val<100:
            continue
        sig=core.signature(v,m,root)
        if sig[0]!=parts[0] or sig[0]>=10:
            continue
        opts.append((val,m.kind,m.args,m,sig))
    if not opts:
        return {}
    val,_,_,m,sig=max(opts,key=lambda r:r[:3])
    rival=max(n for j,n in enumerate(v.scores) if j!=p)
    d=[y-x for x,y in zip(parts[1:],sig[1:],strict=True)]
    # The base sees the real post-trade state and legal actions, but not recent exchange history.
    x=[1,(vp-5.5)/3,(vp-rival)/4,v.turn/100,sum(v.hand)/12,
       (val-bot.score(v,a))/10,*d,
       *(int(m.kind==q)-int(a.kind==q) for q in KINDS)]
    # Receipt-specific cues encode only the focal player's just-finished public exchange.
    sign=1 if not u else -1
    h=[sign*(4-last["rate"])/2,sign*v.bank[take]/19,
       sign*v.hand[take]/4,sign*v.bank[give]/19,
       *(sign*int(take==r) for r in range(5)),
       *(sign*int(give==r) for r in range(5)),
       sign*sum(last["before"])/12,
       sign*(vp-rival)/4]
    return {k:dict(key=k,stage=st,step=i,turn=v.turn,actions=[core.packed(a),core.packed(m)],
                   prior=last,x=x,h=h)}


def jobs(fold):
    return [(SEED+2000*(fold=="hold")+i,i%6,seat,s) for i in range(BOARDS)
            for seat in range(4) for s in (False,True)]


def source_trace(keys,position=None):
    s=core.source(*keys)
    found={}
    last=None
    for i in range(20000):
        if s.game.winner is not None:
            if position is not None:
                raise ValueError("Source terminated before exact menu")
            return {**dict(zip(KEYS,keys,strict=True)),"menus":found}
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and not guard and not locked(bot):
            q=menu(bot,v,a,i,found if position is None else {},last)
            if position is not None and i==position["step"]:
                if q.get(position["key"])!=position:
                    raise ValueError("Exact receipt menu replay mismatch")
                return s
            found.update(q)
        last=exchange(v,a,i) if v.seat==keys[2] else None
        s.advance(a)
    raise ValueError("Unfinished source")


def label(task):
    r,n=task
    p=r["position"]
    s=source_trace(tuple(r[k] for k in KEYS),p)
    actions=[Action(k,tuple(args)) for k,args in p["actions"]]
    ts=design.tapes(r,n)
    return {**r,"position":{**p,"tapes":ts,
              "rollouts":[[branch(s,a,t,r["seat"]) for a in actions] for t in ts]}}


def fit(data):
    rows=[r["position"] for r in data]
    model={}
    y=np.asarray([np.mean([b[0]-a[0] for a,b in p["rollouts"]]) for p in rows])
    for k in ("bare","receipt"):
        x=np.asarray([p["x"] if k=="bare" else p["x"]+p["h"] for p in rows])
        s=np.maximum(.18,np.sqrt(np.square(x).mean(axis=0)))
        u=x/s
        w=np.linalg.solve(u.T@u/len(u)+.65*np.eye(u.shape[1]),u.T@y/len(u))
        model[k]=dict(scale=s.tolist(),w=w.tolist())
    return model


def predict(p,m,k):
    x=p["x"] if k=="bare" else p["x"]+p["h"]
    return float(np.asarray(x)/m[k]["scale"]@m[k]["w"])


def metrics(data,m):
    out={}
    for strict in (False,True):
        rows=[r["position"] for r in data if r["strict"]==strict]
        ba,ca=([predict(p,m,k) for p in rows] for k in ("bare","receipt"))
        picks=[s>=MARGIN for s in ca]
        equal=set(sorted(range(len(rows)),key=lambda i:(-ba[i],i))[:sum(picks)])
        c=Counter()
        for i,p in enumerate(rows):
            choices=(False,True,ba[i]>=MARGIN,i in equal,picks[i])
            c["menus"]+=1
            c["disagree"]+=choices[3]!=choices[4]
            c[p["key"].split(":")[1]]+=1
            c["tapes"]+=len(p["tapes"])
            for k,b in zip(ARMS,choices,strict=True):
                c[k+"_edits"]+=int(b)
                for j,r in enumerate(p["rollouts"]):
                    c[k]+=r[b][0]
                    c[k+("_first" if j<len(p["tapes"])//2 else "_second")]+=r[b][0]-r[0][0]
        out[str(int(strict))]=dict(c)
    return out


def gate(result):
    return all(c["disagree"]>=2 and c["receipt"]>=max(c[k] for k in ARMS[:-1])+2
               and min(c["receipt_first"],c["receipt_second"])>=0 for c in result.values())


def setup():
    init,pins=setup_ref.setup()
    pins["framework"]=pins.pop("job")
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
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),pins=pins)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            rows=list(pool.map(source_trace,jobs(fold),chunksize=2))
            report["files"][fold+"_census"]=core.write_raw(p.with_suffix(f".{fold}-census.json.gz"),rows)
            report["coverage"][fold]=design.coverage(rows)
            selected=design.select(rows,fold)
            print(fold,report["coverage"][fold],"selected",len(selected),flush=True)
            if not selected:
                report["decision"]=f"{fold}: insufficient stage coverage"
                break
            data=list(pool.map(label,((r,TAPES[fold]) for r in selected),chunksize=1))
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
