"""Learn second settlement choices from opening funding under a single blocked tile."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

import numpy as np
from board import TOUCHES
from simulator import Action,COSTS
from train_expert_disagreement import locked
from train_planning_v2 import save
import train_choice_tape_rank as base

core=base.core
SEED=46847000
BOARDS=60
QUOTA={"fit":16,"hold":14}
TAPES={"fit":5,"hold":7}
MARGIN=.035
PIPS=np.array([6-abs(7-i) for i in range(2,13)])
PROB=np.outer(PIPS,PIPS).reshape(-1)/1296
ROAD_SETTLE=np.array(COSTS["road"])+COSTS["settlement"]
DEV=np.asarray(COSTS["buy"])


def need(gain,hand,recipe):
    received=(gain[:,None,:]+gain[None,:,:]).reshape(-1,5)
    return float(PROB @ np.maximum(recipe-hand-received,0).sum(axis=1))


def funding(board,first,site,hand):
    hand=np.asarray(hand,dtype=int).copy()
    gains=np.zeros((11,5),dtype=int)
    tiles=Counter((*TOUCHES[first],*TOUCHES[site]))
    for t in TOUCHES[site]:
        r=board.resources[t]
        if r is not None:
            hand[r]+=1
    for t,n in tiles.items():
        r=board.resources[t]
        if r is not None:
            gains[board.numbers[t]-2,r]+=n
    expansion=need(gains,hand,ROAD_SETTLE)
    development=need(gains,hand,DEV)
    nominal=.8*expansion+.2*development
    blocked=[]
    for t,n in sorted(tiles.items()):
        r=board.resources[t]
        if r is not None:
            g=gains.copy()
            g[board.numbers[t]-2,r]-=n
            blocked.append(.8*need(g,hand,ROAD_SETTLE)+.2*need(g,hand,DEV))
    worst=max(blocked,default=nominal)
    f=[expansion/6,development/3,float(np.sum(PIPS@gains)/36),
       np.count_nonzero(gains.sum(axis=0))/5,np.count_nonzero(gains.sum(axis=1))/11,
       worst/6,(worst-nominal)/6,*list(hand/4)]
    return nominal,worst,[float(x) for x in f]


def capture(b,v,a,i):
    if v.phase!="setup_settlement" or a.kind!="settlement" or a not in v.actions:
        return None
    own=[j for j,p in enumerate(v.buildings) if p==(v.seat,1)]
    if len(own)!=1 or sum(e==v.seat for e in v.roads)!=1:
        return None
    shortlist=sorted(v.actions,key=lambda m:(-b.score(v,m),m.args))[:10]
    if a not in shortlist:
        shortlist[-1]=a
    ranked={m:funding(v.board,own[0],m.args[0],v.hand) for m in shortlist}
    nominal=min(shortlist,key=lambda m:(ranked[m][0],-b.score(v,m),m.args))
    robust=min(shortlist,key=lambda m:(ranked[m][1],ranked[m][0],-b.score(v,m),m.args))
    if len({a,nominal,robust})!=3 or ranked[nominal][0]>=ranked[a][0]-.015 or ranked[robust][1]>=ranked[nominal][1]-.015:
        return None
    arms=(a,nominal,robust)
    xx=[[b.score(v,m)/10,*ranked[m][2]] for m in arms]
    return dict(step=i,first=own[0],actions=[core.packed(m) for m in arms],
                x=xx,nominal=[ranked[m][0] for m in arms],worst=[ranked[m][1] for m in arms])


def census(keys):
    s=core.source(*keys)
    for i in range(17):
        b,v=s.decision()
        before=locked(b)
        a=b.choose(v)
        if v.seat==keys[2] and v.phase=="setup_settlement" and v.buildings.count((v.seat,1))==1:
            return {**dict(zip(base.fw.KEYS,keys,strict=True)),"position":None if before or locked(b) else capture(b,v,a,i)}
        s.advance(a)
    raise ValueError("Second settlement decision missing")


def jobs(fold):
    off={"fit":0,"hold":2000}[fold]
    return [(SEED+off+i,i%6,j,s) for i in range(BOARDS) for j in range(4) for s in (False,True)]


def coverage(rows):
    return {str(int(s)):len({r["seed"] for r in rows if r["strict"]==s and r["position"]}) for s in (False,True)}


def select(rows,fold):
    result=[]
    for strict in (False,True):
        valid=[r for r in rows if r["strict"]==strict and r["position"]]
        used=set()
        c=Counter()
        for _ in range(QUOTA[fold]):
            q=[r for r in valid if r["seed"] not in used]
            if not q:
                return []
            r=min(q,key=lambda r:(c["seat",r["seat"]]+c["order",r["order"]],
                    sha256(f'{r["seed"]}/{r["seat"]}/{strict}'.encode()).digest()))
            used.add(r["seed"])
            c.update((("seat",r["seat"]),("order",r["order"])))
            result.append(r)
    return result


def label(job):
    r,n=job
    p=r["position"]
    s=core.source(*(r[k] for k in base.fw.KEYS))
    for i in range(p["step"]+1):
        b,v=s.decision()
        before=locked(b)
        a=b.choose(v)
        if i!=p["step"]:
            s.advance(a)
    opts=[Action(k,tuple(args)) for k,args in p["actions"]]
    if v.seat!=r["seat"] or before or locked(b) or capture(b,v,a,i)!=p or not all(m in v.actions for m in opts):
        raise ValueError("Exact opening menu did not replay")
    tapes=base.pairs.keys(r,n)
    return dict(r,position=dict(p,tapes=tapes,outcomes=[
        [base.pairs.prior.branch(s,a,t,r["seat"]) for a in opts] for t in tapes]))


def contrasts(r,full):
    v=np.asarray(r["position"]["x"])
    if not full:
        v=np.delete(v,[6,7],axis=1)
    return v


def fit(rows,full):
    x,y=[],[]
    for r in rows:
        v=contrasts(r,full)
        for i,j in base.PAIRS:
            x.append(v[j]-v[i])
            y.append(np.mean([t[j][0]-t[i][0] for t in r["position"]["outcomes"]]))
    x,y=np.asarray(x),np.asarray(y)
    scale=np.maximum(np.sqrt(np.mean(x*x,axis=0)),.1)
    z=x/scale
    return dict(scale=scale.tolist(),w=np.linalg.solve(z.T@z/len(z)+.35*np.eye(z.shape[1]),z.T@y/len(z)).tolist())


def scores(rows,m,full):
    x=np.stack([contrasts(r,full) for r in rows])
    return ((x[:,1:]-x[:,:1])/m["scale"])@m["w"]


def metrics(rows,m):
    out={}
    for strict in (False,True):
        g=[r for r in rows if r["strict"]==strict]
        plain=scores(g,m["plain"],False)
        full=scores(g,m["full"],True)
        use={i for i,x in enumerate(full) if max(x)>=MARGIN}
        same=set(sorted(range(len(g)),key=lambda i:(-max(plain[i]),i))[:len(use)])
        c=Counter()
        for i,r in enumerate(g):
            j,k=int(np.argmax(plain[i]))+1,int(np.argmax(full[i]))+1
            picks=dict(natural=0,nominal=1,robust=2,plain=j if max(plain[i])>=MARGIN else 0,
                       matched=j if i in same else 0,full=k if i in use else 0)
            c.update(menus=1,different=int(picks["full"]!=picks["matched"]))
            for a,v in picks.items():
                c[a+"_edits"]+=int(v!=0)
            for t,y in enumerate(r["position"]["outcomes"]):
                c["tapes"]+=1
                for a,v in picks.items():
                    c[a]+=y[v][0]
                    c[a+("_first" if t<len(r["position"]["outcomes"])//2 else "_second")]+=y[v][0]
        out[str(int(strict))]=dict(c)
    return out


def gate(m):
    return all(min(c["full_edits"],c["different"])>=4 and
               c["full"]>=max(c[k] for k in ("natural","nominal","robust","plain","matched"))+2 and
               all(c["full"+h]>=c["natural"+h] for h in ("_first","_second")) for c in m.values())


def setup():
    init,pins=base.fw.setup()
    pins["resilience_job"]=sha256(Path(__file__).read_bytes()).hexdigest()
    pins["board"]=sha256(Path("board.py").read_bytes()).hexdigest()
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
            print(fold,report[fold],flush=True)
            if fold=="hold":
                report["gate"]=gate(report[fold])
    report["decision"]=("Queue prospective validation" if report["gate"] else
                        "No advancement from conditional diagnostic" if "hold" in report else
                        "Insufficient independent three-way opening menus")
    save(p,report)


if __name__=="__main__":
    main()
