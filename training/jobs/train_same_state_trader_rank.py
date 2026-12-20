"""Train mean and robust rankings on the same state under two trader continuations."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from simulator import Action
from train_expert_disagreement import fit,locked,predict
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch,memory
import train_graph_proposal_strata as fw

core=fw.ref.core
KEYS=fw.KEYS
SEED=45847000
BOARDS=48
QUOTA={"fit":12,"hold":10}
TAPES={"fit":6,"hold":10}
MARGIN=.04


def capture(bot,v,a,step):
    if a.kind in ("settlement","city"):
        return None
    options=core.capture(bot,v,a,{},step)
    viable=[(k,p) for k,p in options.items() if -1<=p["x"][-1]]
    if viable:
        k,p=max(viable,key=lambda item:(item[1]["x"][-1],item[0]))
        return dict(p,direction=k)
    return None


def census(keys):
    s=core.source(*keys)
    for i in range(20000):
        if s.game.winner is not None:
            p=None
            break
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and not guard and not locked(bot):
            p=capture(bot,v,a,i)
            if p:
                break
        s.advance(a)
    else:
        raise ValueError("Unfinished source game")
    return {**dict(zip(KEYS,keys,strict=True)),"menus":{"economic":p} if p else {}}


def switch(s,focal,strict):
    """Clone prior private state, changing only opponents' future trade wrapper."""
    t=deepcopy(s,memory(s))
    for j,b in enumerate(t.bots):
        if j==focal:
            continue
        wrapper=isinstance(b,core.core.Conservative)
        if strict and not wrapper:
            t.bots[j]=core.core.Conservative(b)
        elif not strict and wrapper:
            t.bots[j]=b.bot
    t.observers=[(j,b.observe) for j,b in enumerate(t.bots) if hasattr(b,"observe")]
    t.observer_seats=tuple(j for j,_ in t.observers)
    return t


def labels(job):
    r,n=job
    p=r["position"]
    s=core.source(*(r[k] for k in KEYS))
    for i in range(p["step"]+1):
        bot,v=s.decision()
        before=locked(bot)
        a=bot.choose(v)
        if i!=p["step"]:
            s.advance(a)
    if v.seat!=r["seat"] or before or locked(bot) or capture(bot,v,a,i)!=p:
        raise ValueError("Wrong natural prefix")
    opts=[Action(k,tuple(z)) for k,z in p["actions"]]
    altered=[switch(s,r["seat"],strict) for strict in (False,True)]
    k=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(k*16,k*16+n))
    outcomes=[[[branch(t,m,x,r["seat"]) for m in opts] for t in altered] for x in tapes]
    return dict(r,position=dict(p,tapes=tapes,rollouts=outcomes))


def fit_heads(data):
    def rows(mode):
        return [{"position":{"x":r["position"]["x"],"rollouts":[pair for m,y in enumerate(r["position"]["rollouts"])
                 for h,pair in enumerate(y) if mode is None or h==mode]}} for r in data]
    return {k:fit(rows(mode)) for k,mode in (("mean",None),("ordinary",0),("conservative",1))}


def metrics(data,heads):
    result={}
    for native in (False,True):
        p=[r["position"] for r in data if r["strict"]==native]
        avg=[predict(heads["mean"],x["x"]) for x in p]
        use={i for i,x in enumerate(p) if min(predict(heads[k],x["x"]) for k in ("ordinary","conservative"))>=MARGIN}
        matched=set(sorted(range(len(p)),key=lambda i:(-avg[i],i))[:len(use)])
        for tail in (0,1):
            c=Counter()
            for i,x in enumerate(p):
                pick=dict(mean=avg[i]>=MARGIN,robust=i in use,matched=i in matched)
                for k,b in pick.items():
                    c[k+"_edits"]+=int(b)
                c["menus"]+=1
                for j,y in enumerate(x["rollouts"]):
                    w=y[tail]
                    c["pairs"]+=1
                    c["anchor"]+=w[0][0]
                    c["always"]+=w[1][0]
                    for k,b in pick.items():
                        c[k]+=w[int(b)][0]
                    c["robust_"+("first" if j<len(x["rollouts"])//2 else "second")]+=w[int(pick["robust"])][0]-w[0][0]
            result[f"{int(native)}:{tail}"]=dict(c)
    return result


def gate(m):
    return all(c["robust_edits"]>=3 and c["robust"]>=max(c[k] for k in ("anchor","always","mean","matched"))+1
               and min(c["robust_first"],c["robust_second"])>=0 for c in m.values())


def configure():
    fw.SEED=SEED
    fw.BOARDS=BOARDS
    fw.BUCKETS=("economic",)
    fw.QUOTA=QUOTA


def setup():
    init,pins=fw.setup()
    pins["framework"]=pins.pop("job")
    pins["job"]=sha256(Path(__file__).read_bytes()).hexdigest()
    return init,pins


def main():
    configure()
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    p=a.output
    p.parent.mkdir(parents=True,exist_ok=True)
    init,pins=setup()
    out=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=SEED,boards=BOARDS,
             quota=QUOTA,tapes=TAPES,files={},coverage={},pins=pins,gate=False)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=init) as pool:
        for k in ("fit","hold"):
            rows=list(pool.map(census,fw.jobs(k),chunksize=3))
            out["coverage"][k]=fw.coverage(rows)
            out["files"][k+"_census"]=core.write_raw(p.with_suffix(f".{k}-census.json.gz"),rows)
            chosen=fw.select(rows,k)
            print(k,out["coverage"][k],len(chosen),flush=True)
            if not chosen:
                out["decision"]="Insufficient independent menus"
                break
            data=list(pool.map(labels,((r,TAPES[k]) for r in chosen)))
            out["files"][k+"_labels"]=core.write_raw(p.with_suffix(f".{k}-labels.json.gz"),data)
            if k=="fit":
                model=fit_heads(data)
                m=p.with_suffix(".model.json")
                save(m,model)
                out["files"]["model"]=sha256(m.read_bytes()).hexdigest()
            out[k]=metrics(data,model)
            print(k,out[k],flush=True)
            if k=="hold":
                out["gate"]=gate(out[k])
                out["decision"]="Queue 1,008-game prospective comparison" if out["gate"] else "No advancement from paired diagnostic"
    save(p,out)


if __name__=="__main__":
    main()
