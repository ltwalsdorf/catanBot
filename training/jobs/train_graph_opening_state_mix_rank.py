"""Test whether actual alternate openings improve a midgame legal-action ranker."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

import numpy as np

from simulator import Action
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_coverage_first_rank as core
import train_graph_proposal_strata as setup_ref
import train_menu_relative_rank as design
import validate_strong as standard

SEED=47847000
BOARDS=48
KEYS=(*design.KEYS,"donor")
TAPES={"fit":6,"hold":6}
QUOTA={"fit":6,"hold":4}
KINDS=design.KINDS
ARMS=("natural","alternate","incumbent_only","matched","mixed")
MARGIN=.045


def choose_opening(v,a,teacher,layout):
    """The adviser sees the actor's normal view and is used for the first pair only."""
    if len(layout)>=2 or v.phase not in ("setup_settlement","setup_road"):
        return a
    b=a if teacher is None else teacher.choose(v)
    if b not in v.actions or b.kind!=a.kind:
        raise ValueError("Illegal teacher placement")
    layout.append([core.packed(a),core.packed(b)])
    return b


def menu(b,v,a,i,found):
    p=v.seat
    own=v.scores[p]
    if (v.phase!="main" or v.offer is not None or not 4<=own<=7 or max(v.scores)>=9
            or a.kind not in KINDS or a not in v.actions
            or any(m.kind in ("city","settlement") for m in v.actions)):
        return {}
    st=design.STAGES[int(own>=6)]
    legal=[m for m in v.actions if m.kind in KINDS]
    values={m:b.score(v,m) for m in legal}
    if max(values.values())>=100:
        return {}
    root=core.initial(v)
    sig=core.signature(v,a,root)
    if sig[0]>=10:
        return {}
    for m in sorted(legal,key=lambda m:(values[m],m.kind,m.args),reverse=True):
        k=st+":"+a.kind+">"+m.kind
        if k in found or a.kind==m.kind or values[m]<values[a]-8:
            continue
        q=core.signature(v,m,root)
        if q[0]!=sig[0] or q[0]>=10 or q==sig:
            continue
        dx=[y-x for x,y in zip(sig[1:],q[1:],strict=True)]
        h=[(own-5.5)/3,(own-max(x for j,x in enumerate(v.scores) if p!=j))/4,v.turn/100]
        u=[*dx,*(int(m.kind==k)-int(a.kind==k) for k in KINDS),(values[m]-values[a])/10]
        return {k:dict(key=k,stage=st,step=i,turn=v.turn,
                       actions=[core.packed(a),core.packed(m)],x=[1,*h,*u,*(z*t for z in h for t in u)])}
    return {}


def run_source(keys,target=None):
    seed,order,seat,strict,donor=keys
    s=core.source(seed,order,seat,strict)
    teacher=standard.bot("graph",seed,seat) if donor else None
    selected={}
    layout=[]
    for i in range(20000):
        if s.game.winner is not None or (target is None and len(selected)>=4 and
            len({p["stage"] for p in selected.values()})==2):
            if target is not None:
                raise ValueError("Labeled tick was not present")
            return {**dict(zip(KEYS,keys,strict=True)),"opening":layout,"menus":selected}
        b,v=s.decision()
        guard=locked(b)
        a=b.choose(v)
        if v.seat==seat:
            if not guard and not locked(b) and (not donor or any(x!=y for x,y in layout)):
                f=menu(b,v,a,i,selected if target is None else {})
                if target is not None and i==target["position"]["step"]:
                    if layout!=target["opening"] or f.get(target["position"]["key"])!=target["position"]:
                        # Earlier discarded directions may change which legal alternative was selected.
                        k=target["position"]["key"]
                        block={design.STAGES[int(v.scores[seat]>=6)]+":"+a.kind+">"+kind
                               for kind in KINDS if not k.endswith(">"+kind)}
                        if layout!=target["opening"] or menu(b,v,a,i,block).get(k)!=target["position"]:
                            raise ValueError("Exact opening and legal menu were not reproduced")
                    return s
                # Cap per stage without discarding opportunity for the other stage.
                for k,p in f.items():
                    if sum(q["stage"]==p["stage"] for q in selected.values())<2:
                        selected[k]=p
            a=choose_opening(v,a,teacher,layout)
        s.advance(a)
    raise ValueError("Unfinished source")


def jobs(fold):
    return [(SEED+2000*(fold=="hold")+i,i%6,p,s,d) for i in range(BOARDS)
            for p in range(4) for s in (False,True) for d in (False,True)]


def coverage(rows):
    out={}
    for strict in (False,True):
        for donor in (False,True):
            pool=[r for r in rows if (r["strict"],r["donor"])==(strict,donor)]
            out[f"{int(strict)}/{int(donor)}"]=dict(
                sources=len(pool),diverged=sum(any(a!=b for a,b in r["opening"]) for r in pool),
                **{st:len({r["seed"] for r in pool if any(m["stage"]==st for m in r["menus"].values())})
                   for st in design.STAGES})
    return out


def select(rows,fold):
    output=[]
    for s in (False,True):
        used=set()
        for d in (True,False):
            for st in reversed(design.STAGES):
                pool=[(r,m) for r in rows if r["strict"]==s and r["donor"]==d
                      for m in r["menus"].values() if m["stage"]==st]
                c=Counter()
                for _ in range(QUOTA[fold]):
                    choices=[(r,m) for r,m in pool if r["seed"] not in used]
                    if not choices:
                        return []
                    def rank(pair):
                        r,m=pair
                        return (c[m["key"]],c["seat",r["seat"]]+c["order",r["order"]],
                                sha256(f'{r["seed"]}/{r["seat"]}/{m["key"]}'.encode()).digest())
                    r,m=min(choices,key=rank)
                    used.add(r["seed"])
                    c.update([m["key"],("seat",r["seat"]),("order",r["order"])])
                    output.append({**{k:r[k] for k in KEYS},"opening":r["opening"],"position":m})
    return output


def tapes(r,n):
    key=(((r["seed"]*4+r["seat"])*2+int(r["strict"]))*2+int(r["donor"]))*20000+r["position"]["step"]
    return list(range(key*16,key*16+n))


def label(task):
    r,n=task
    p=r["position"]
    s=run_source(tuple(r[k] for k in KEYS),r)
    ts=tapes(r,n)
    moves=[Action(k,tuple(args)) for k,args in p["actions"]]
    return {**r,"position":{**p,"tapes":ts,"rollouts":[[branch(s,m,t,r["seat"]) for m in moves] for t in ts]}}


def fit(data):
    buckets={(s,d,st):[r for r in data if (r["strict"],r["donor"],r["position"]["stage"])==(s,d,st)]
             for s in (False,True) for d in (False,True) for st in design.STAGES}
    out={}
    for name in ("incumbent_only","mixed"):
        p=[q["position"] for (_,d,_),rows in buckets.items()
           for q in (rows[:QUOTA["fit"]//2] if name=="mixed" else ([] if d else rows))]
        x=np.asarray([r["x"] for r in p])
        y=np.asarray([np.mean([b[0]-a[0] for a,b in r["rollouts"]]) for r in p])
        scale=np.maximum(.15,np.sqrt(np.square(x).mean(axis=0)))
        u=x/scale
        w=np.linalg.solve(u.T@u/len(u)+.65*np.eye(u.shape[1]),u.T@y/len(u))
        out[name]=dict(scale=scale.tolist(),w=w.tolist(),fit_menus=len(x))
    return out


def metrics(rows,model):
    out={}
    for s in (False,True):
        for d in (False,True):
            p=[r["position"] for r in rows if r["strict"]==s and r["donor"]==d]
            def scores(name):
                m=model[name]
                return [float(np.asarray(x["x"])/m["scale"]@m["w"]) for x in p]
            a,b=scores("incumbent_only"),scores("mixed")
            edits=[x>=MARGIN for x in b]
            budget=set(sorted(range(len(p)),key=lambda i:(-a[i],i))[:sum(edits)])
            c=Counter()
            for i,q in enumerate(p):
                picks=(False,True,a[i]>=MARGIN,i in budget,edits[i])
                c["disagreement"]+=picks[-1]!=picks[-2]
                c["tapes"]+=len(q["tapes"])
                c["menus"]+=1
                for name,z in zip(ARMS,picks,strict=True):
                    c[name+"_edits"]+=int(z)
                    for k,row in enumerate(q["rollouts"]):
                        c[name]+=row[z][0]
                        c[name+("_first" if k<len(q["tapes"])//2 else "_second")]+=row[z][0]-row[0][0]
            out[f"{int(s)}/{int(d)}"]=dict(c)
    return out


def gate(r):
    return all(v["disagreement"]>=2 and v["mixed"]>=max(v[k] for k in ARMS[:-1])+2
               and min(v["mixed_first"],v["mixed_second"])>=0 for v in r.values())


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
    r=dict(seed=SEED,boards=BOARDS,quota=QUOTA,tapes=TAPES,files={},coverage={},gate=False,
           pins=pins,base=check_output(["git","rev-parse","HEAD"],text=True).strip())
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            raw=list(pool.map(run_source,jobs(fold),chunksize=2))
            r["files"][fold+"_census"]=core.write_raw(p.with_suffix(f".{fold}-census.json.gz"),raw)
            r["coverage"][fold]=coverage(raw)
            sel=select(raw,fold)
            print(fold,r["coverage"][fold],"selected",len(sel),flush=True)
            if not sel:
                r["decision"]=f"{fold}: insufficient balanced opening coverage"
                break
            data=list(pool.map(label,((u,TAPES[fold]) for u in sel),chunksize=1))
            r["files"][fold+"_labels"]=core.write_raw(p.with_suffix(f".{fold}-labels.json.gz"),data)
            if fold=="fit":
                m=fit(data)
                mp=p.with_suffix(".model.json")
                save(mp,m)
                r["files"]["model"]=sha256(mp.read_bytes()).hexdigest()
            r[fold]=metrics(data,m)
            print(fold,r[fold],flush=True)
            if fold=="hold":
                r["gate"]=gate(r[fold])
                r["decision"]="Queue fresh 1008-game comparison" if r["gate"] else "No advancement from diagnostic"
        save(p,r)


if __name__=="__main__":
    main()
