"""Compare discordant-tape preference fitting with squared outcome differences."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

import numpy as np
from simulator import Action
from train_expert_disagreement import locked
from train_planning_v2 import save
import train_graph_proposal_strata as fw
import train_joint_paid_menus as triple
import train_paid_move_transfer as pairs

core=triple.core
SEED=46347000
BOARDS=60
TAPES=dict(fit=6,hold=8)
QUOTA=dict(fit=20,hold=16)
MARGIN=.04
PAIRS=((0,1),(0,2),(1,2))


def capture(bot,v,a,step):
    if a.kind not in core.KINDS[:-1]:
        return None
    moves=core.capture(bot,v,a,{},step)
    wait=moves.get(a.kind+">end")
    paid=[p for d,p in moves.items() if not d.endswith(">end") and p["x"][-1]>=-.6]
    if not wait or not paid or wait["x"][-1]<-1:
        return None
    p=max(paid,key=lambda q:(q["x"][-1],q["actions"][1]))
    return dict(step=step,turn=v.turn,actions=[*p["actions"],wait["actions"][1]],x=[p["x"],wait["x"]])


def census(keys):
    sim=core.source(*keys)
    for step in range(20000):
        if sim.game.winner is not None:
            return {**dict(zip(fw.KEYS,keys,strict=True)),"position":None}
        bot,v=sim.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and not guard and not locked(bot):
            p=capture(bot,v,a,step)
            if p:
                return {**dict(zip(fw.KEYS,keys,strict=True)),"position":p}
        sim.advance(a)
    raise RuntimeError("Unfinished census")


def select(rows,fold):
    result=[]
    for strict in (False,True):
        candidates=[r for r in rows if r["strict"]==strict and r["position"]]
        count=Counter()
        for _ in range(QUOTA[fold]):
            eligible=[r for r in candidates if not count["board",r["seed"]]]
            if not eligible:
                return []
            def priority(r):
                kinds=tuple(a[0] for a in r["position"]["actions"])
                return (count["family",kinds],count["seat",r["seat"]]+count["order",r["order"]],
                        sha256(f'{r["seed"]}/{r["seat"]}/{strict}'.encode()).digest())
            r=min(eligible,key=priority)
            count.update((("board",r["seed"]),("seat",r["seat"]),("order",r["order"]),
                          ("family",tuple(a[0] for a in r["position"]["actions"]))))
            result.append(r)
    return result


def label(job):
    r,n=job
    p=r["position"]
    sim=core.source(*(r[k] for k in fw.KEYS))
    for i in range(p["step"]+1):
        bot,v=sim.decision()
        before=locked(bot)
        a=bot.choose(v)
        if i!=p["step"]:
            sim.advance(a)
    moves=[Action(k,tuple(args)) for k,args in p["actions"]]
    if v.seat!=r["seat"] or before or locked(bot) or capture(bot,v,a,i)!=p or not all(m in v.actions for m in moves):
        raise ValueError("Protected or unreproducible menu")
    tapes=pairs.keys(r,n)
    return dict(r,position=dict(p,tapes=tapes,outcomes=[
        [pairs.prior.branch(sim,m,t,r["seat"]) for m in moves] for t in tapes]))


def contrasts(rows):
    x,w,l=[],[],[]
    for r in rows:
        p=r["position"]
        z=triple.inputs(p)
        z=np.vstack((np.zeros_like(z[0]),z))
        y=np.asarray(p["outcomes"])[:,:,0]
        for i,j in PAIRS:
            x.append(z[j]-z[i])
            w.append(np.mean(y[:,j]>y[:,i]))
            l.append(np.mean(y[:,i]>y[:,j]))
    return map(np.asarray,(x,w,l))


def fit(rows):
    x,w,l=contrasts(rows)
    scale=np.maximum(np.sqrt(np.mean(x*x,axis=0)),.1)
    x=x/scale
    n=len(x)
    reg=.35*np.eye(x.shape[1])
    ridge=np.linalg.solve(x.T@x/n+reg,x.T@(w-l)/n)
    # Each menu and tape gets the same total weighting. Concordant pairs
    # carry zero directional evidence; their weight is not redistributed.
    b=np.zeros_like(ridge)
    for _ in range(20):
        p=1/(1+np.exp(-np.clip(x@b,-40,40)))
        g=x.T@((w+l)*p-w)/n+reg@b
        h=x.T@(((w+l)*p*(1-p))[:,None]*x)/n+reg
        step=np.linalg.solve(h,g)
        b-=step
        if np.linalg.norm(step)<1e-9:
            break
    return dict(scale=scale.tolist(),ridge=ridge.tolist(),logistic=b.tolist())


def metrics(rows,model):
    result={}
    for strict in (False,True):
        selected=[r["position"] for r in rows if r["strict"]==strict]
        x=np.asarray([triple.inputs(p) for p in selected])/model["scale"]
        ridge=x@model["ridge"]
        logistic=x@model["logistic"]
        def pick(scores,i):
            j=int(np.argmax(scores[i]))
            return j+1 if scores[i,j]>=MARGIN else 0
        used={i for i in range(len(x)) if pick(logistic,i)}
        matches=set(sorted(range(len(x)),key=lambda i:(-max(ridge[i]),i))[:len(used)])
        out=Counter()
        for i,p in enumerate(selected):
            choices=dict(anchor=0,paid=1,wait=2,ridge=pick(ridge,i),logistic=pick(logistic,i),
                         matched=int(np.argmax(ridge[i]))+1 if i in matches else 0)
            out["menus"]+=1
            out["different"]+=int(choices["logistic"]!=choices["matched"])
            for k,j in choices.items():
                out[k+"_edits"]+=int(j!=0)
            for t,roll in enumerate(p["outcomes"]):
                out["tapes"]+=1
                for k,j in choices.items():
                    out[k]+=roll[j][0]
                    out[k+("_first" if t<len(p["outcomes"])//2 else "_second")]+=roll[j][0]
        result[str(int(strict))]=dict(out)
    return result


def gate(results):
    return all(c["logistic_edits"]>=4 and c["different"]>=4 and
               c["logistic"]>=max(c[k] for k in ("anchor","ridge","matched","paid","wait"))+2 and
               all(c["logistic_"+h]>=c["anchor_"+h] for h in ("first","second")) for c in results.values())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    p=a.output
    p.parent.mkdir(parents=True,exist_ok=True)
    init,pins=fw.setup()
    pins["choice_job"]=sha256(Path(__file__).read_bytes()).hexdigest()
    report=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                seed=SEED,boards=BOARDS,tapes=TAPES,quota=QUOTA,files={},coverage={},pins=pins,gate=False)
    def raw(name,rows):
        report["files"][name]=core.write_raw(p.with_suffix(f".{name}.json.gz"),rows)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=init) as pool:
        for fold,off in (("fit",0),("hold",2000)):
            jobs=[(SEED+off+i,i%6,s,b) for i in range(BOARDS) for s in range(4) for b in (False,True)]
            rows=list(pool.map(census,jobs,chunksize=3))
            raw(fold+"-census",rows)
            report["coverage"][fold]={str(int(s)):len({r["seed"] for r in rows if r["strict"]==s and r["position"]})
                                      for s in (False,True)}
            chosen=select(rows,fold)
            print(fold,report["coverage"][fold],len(chosen),flush=True)
            if not chosen:
                report["decision"]="Insufficient independent menu coverage"
                break
            data=list(pool.map(label,((r,TAPES[fold]) for r in chosen)))
            raw(fold+"-labels",data)
            if fold=="fit":
                model=fit(data)
                m=p.with_suffix(".model.json")
                save(m,model)
                report["files"]["model"]=sha256(m.read_bytes()).hexdigest()
            report[fold]=metrics(data,model)
            print(fold,report[fold],flush=True)
            if fold=="hold":
                report["gate"]=gate(report[fold])
                report["decision"]="Queue full-game validation" if report["gate"] else "No advancement from conditional diagnostic"
    save(p,report)


if __name__=="__main__":
    main()
