"""Test real disagreements between nominal and stressed opening funding proposals."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from subprocess import check_output

import numpy as np
from simulator import Action
from train_planning_v2 import save
import train_second_site_robber_resilience as prior

core=prior.core
base=prior.base
SEED=46947000
BOARDS=120
QUOTA={"fit":22,"hold":18}
TAPES={"fit":6,"hold":8}
MARGIN=.035


def capture(b,v,a,i):
    if v.phase!="setup_settlement" or a.kind!="settlement" or a not in v.actions:
        return None
    own=[j for j,p in enumerate(v.buildings) if p==(v.seat,1)]
    if len(own)!=1 or sum(e==v.seat for e in v.roads)!=1:
        return None
    q=sorted(v.actions,key=lambda m:(-b.score(v,m),m.args))[:10]
    if a not in q:
        q[-1]=a
    f={m:prior.funding(v.board,own[0],m.args[0],v.hand) for m in q}
    nominal=min(q,key=lambda m:(f[m][0],-b.score(v,m),m.args))
    robust=min(q,key=lambda m:(f[m][1],f[m][0],-b.score(v,m),m.args))
    if nominal==robust or f[robust][1]>=f[nominal][1]-.015:
        return None
    opts=list(dict.fromkeys((a,nominal,robust)))
    return dict(step=i,first=own[0],actions=[core.packed(m) for m in opts],
                x=[[b.score(v,m)/10,*f[m][2]] for m in opts],
                nominal=[f[m][0] for m in opts],worst=[f[m][1] for m in opts],
                fixed={"natural":0,"nominal":opts.index(nominal),"robust":opts.index(robust)})


def census(keys):
    s=core.source(*keys)
    for i in range(17):
        b,v=s.decision()
        before=prior.locked(b)
        a=b.choose(v)
        if v.seat==keys[2] and v.phase=="setup_settlement" and v.buildings.count((v.seat,1))==1:
            return {**dict(zip(base.fw.KEYS,keys,strict=True)),"position":None if before or prior.locked(b) else capture(b,v,a,i)}
        s.advance(a)
    raise ValueError("Second settlement not reached")


def jobs(fold):
    off={"fit":0,"hold":2000}[fold]
    return [(SEED+off+i,i%6,j,False) for i in range(BOARDS) for j in range(4)]


def coverage(rows):
    q=[r for r in rows if r["position"]]
    return dict(boards=len({r["seed"] for r in q}),menus=len(q),
                arity=dict(sorted(Counter(str(len(r["position"]["actions"])) for r in q).items())))


def select(rows,fold):
    q=[r for r in rows if r["position"]]
    seen=set()
    c=Counter()
    result=[]
    for _ in range(QUOTA[fold]):
        viable=[r for r in q if r["seed"] not in seen]
        if not viable:
            return []
        r=min(viable,key=lambda r:(c["arity",len(r["position"]["actions"])],
            c["seat",r["seat"]]+c["order",r["order"]],sha256(f'{r["seed"]}/{r["seat"]}'.encode()).digest()))
        c.update((("arity",len(r["position"]["actions"])),("seat",r["seat"]),("order",r["order"])))
        seen.add(r["seed"])
        result.extend(dict(r,strict=s) for s in (False,True))
    return result


def keys(r,n):
    return base.pairs.keys(dict(r,strict=False),n)


def label(job):
    r,n=job
    p=r["position"]
    s=core.source(*(r[k] for k in base.fw.KEYS))
    for i in range(p["step"]+1):
        b,v=s.decision()
        before=prior.locked(b)
        a=b.choose(v)
        if i!=p["step"]:
            s.advance(a)
    opts=[Action(k,tuple(args)) for k,args in p["actions"]]
    if v.seat!=r["seat"] or before or prior.locked(b) or capture(b,v,a,i)!=p or not all(m in v.actions for m in opts):
        raise ValueError("Cross-style prefix or legal site did not replay")
    tapes=keys(r,n)
    return dict(r,position=dict(p,tapes=tapes,outcomes=[
        [base.pairs.prior.branch(s,a,t,r["seat"]) for a in opts] for t in tapes]))


def fit(rows,full):
    x,y,w=[],[],[]
    for r in rows:
        p=r["position"]
        f=prior.contrasts(r,full)
        pairs=list(combinations(range(len(f)),2))
        for i,j in pairs:
            x.append(f[j]-f[i])
            y.append(np.mean([t[j][0]-t[i][0] for t in p["outcomes"]]))
            w.append(1/len(pairs))
    x,y,w=map(np.asarray,(x,y,w))
    w=w/w.sum()
    scale=np.maximum(np.sqrt(np.sum(w[:,None]*x*x,axis=0)),.1)
    z=x/scale
    coef=np.linalg.solve(z.T@(w[:,None]*z)+.35*np.eye(z.shape[1]),z.T@(w*y))
    return dict(scale=scale.tolist(),w=coef.tolist())


def score(r,m,full):
    v=prior.contrasts(r,full)
    return ((v[1:]-v[:1])/m["scale"])@m["w"]


def metrics(rows,m):
    out={}
    for strict in (False,True):
        g=[r for r in rows if r["strict"]==strict]
        plain=[score(r,m["plain"],False) for r in g]
        full=[score(r,m["full"],True) for r in g]
        use={i for i,q in enumerate(full) if max(q)>=MARGIN}
        same=set(sorted(range(len(g)),key=lambda i:(-max(plain[i]),i))[:len(use)])
        total=Counter()
        arity={str(n):Counter() for n in (2,3)}
        for i,r in enumerate(g):
            p=r["position"]
            j,k=int(np.argmax(plain[i]))+1,int(np.argmax(full[i]))+1
            picks=dict(**p["fixed"],plain=j if max(plain[i])>=MARGIN else 0,
                       matched=j if i in same else 0,full=k if i in use else 0)
            for c in (total,arity[str(len(p["actions"]))]):
                c.update(menus=1,different=int(picks["full"]!=picks["matched"]))
                for h,v in picks.items():
                    c[h+"_edits"]+=int(v!=0)
                for t,y in enumerate(p["outcomes"]):
                    c["tapes"]+=1
                    for h,v in picks.items():
                        c[h]+=y[v][0]
                        c[h+("_first" if t<len(p["outcomes"])//2 else "_second")]+=y[v][0]
        out[str(int(strict))]=dict(total=dict(total),arity={k:dict(c) for k,c in arity.items()})
    return out


def gate(m):
    return all(min(c["full_edits"],c["different"])>=4 and
               c["full"]>=max(c[k] for k in ("natural","nominal","robust","plain","matched"))+2 and
               all(c["full"+h]>=c["natural"+h] for h in ("_first","_second"))
               for c in (g["total"] for g in m.values()))


def setup():
    init,pins=prior.setup()
    pins["paired_setup_job"]=sha256(Path(__file__).read_bytes()).hexdigest()
    return init,pins


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    p=a.output
    p.parent.mkdir(parents=True,exist_ok=True)
    init,pins=setup()
    report=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=SEED,boards=BOARDS,
                quota=QUOTA,tapes=TAPES,pins=pins,files={},coverage={},gate=False)
    def raw(n,rows):
        report["files"][n]=core.write_raw(p.with_suffix(f".{n}.json.gz"),rows)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            rows=list(pool.map(census,jobs(fold),chunksize=3))
            raw(fold+"-census",rows)
            plan=select(rows,fold)
            report["coverage"][fold]=coverage(rows)
            print(fold,report["coverage"][fold],len(plan),flush=True)
            if not plan:
                break
            data=list(pool.map(label,((r,TAPES[fold]) for r in plan)))
            raw(fold+"-labels",data)
            if fold=="fit":
                m=dict(plain=fit(data,False),full=fit(data,True))
                path=p.with_suffix(".model.json")
                save(path,m)
                report["files"]["model"]=sha256(path.read_bytes()).hexdigest()
            report[fold]=metrics(data,m)
            print(fold,{k:v["total"] for k,v in report[fold].items()},flush=True)
            if fold=="hold":
                report["gate"]=gate(report[fold])
    report["decision"]=("Queue complete validation" if report["gate"] else
                        "No advancement from conditional diagnostic" if "hold" in report else
                        "Insufficient independent boards with divergent sites")
    save(p,report)


if __name__=="__main__":
    main()
