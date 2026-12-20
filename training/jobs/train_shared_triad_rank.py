"""Balance archived terminal labels and test transfer across point and economy menus."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np
from simulator import Action
from train_expert_disagreement import locked
from train_planning_v2 import save
import train_first_point_access as pre
import train_point_triads as point

base=pre.base
core=base.core
SEED=46747000
BOARDS=60
QUOTA=10
TAPES=8
MARGIN=.04
DOMAINS=("point","economy")
PINS={
    444:"6aec16697a326fb4598d74f8ede3cc42555e5796aa7fb13ea21f37ab73b6ce9b",
    446:"22e3d5190e3979b529ab5f61e6218288b71648fb2bbc2376d9ea2e2e54a37cf4",
    447:"362a2c5900d271b563c98afa4227c059e25b2f2a7879abda5d1075b6756fc531",
}
WEIGHT={444:.25,446:.50,447:.25}
SOURCE_DOMAIN={444:"economy",446:"point",447:"economy"}


def setup():
    init,pins=pre.setup()
    pins["transfer_job"]=sha256(Path(__file__).read_bytes()).hexdigest()
    pins["point_menu"]=sha256(Path(point.__file__).read_bytes()).hexdigest()
    corpus={}
    boards=set()
    for run,sha in PINS.items():
        data=Path(f"experiments/challengers/{run}/paired.fit-labels.json.gz").read_bytes()
        if sha256(data).hexdigest()!=sha:
            raise ValueError("Unexpected fitting archive")
        rows=json.loads(gzip.decompress(data))
        seeds={r["seed"] for r in rows}
        if boards&seeds or not rows:
            raise ValueError("Duplicate board between fitting archives")
        boards.update(seeds)
        corpus[run]=rows
    return init,pins,corpus


def spin(domain):
    return 1 if domain=="point" else -1


def system(corpus,weights):
    x,y,w,s=[],[],[],[]
    for run,weight in weights.items():
        for strict in (False,True):
            rows=[r for r in corpus[run] if r["strict"]==strict]
            for r in rows:
                p=r["position"]
                f=base.triple.inputs(p)
                f=np.vstack((np.zeros_like(f[0]),f))
                for i,j in base.PAIRS:
                    x.append(f[j]-f[i])
                    y.append(np.mean([t[j][0]-t[i][0] for t in p["outcomes"]]))
                    s.append(spin(SOURCE_DOMAIN[run]))
                    w.append(weight/(2*len(rows)*len(base.PAIRS)))
    return tuple(map(np.asarray,(x,y,w,s)))


def solve(x,y,w,penalty):
    return np.linalg.solve(x.T@(w[:,None]*x)+np.diag(penalty),x.T@(w*y)).tolist()


def fit(corpus):
    x,y,w,s=system(corpus,WEIGHT)
    scale=np.maximum(np.sqrt(np.sum(w[:,None]*x*x,axis=0)),.1)
    z=x/scale
    ridge=np.full(z.shape[1],.35)
    shared=solve(z,y,w,ridge)
    residual=solve(np.column_stack((z,z*s[:,None])),y,w,np.r_[ridge,2*ridge])
    local={}
    for domain,run in (("point",446),("economy",447)):
        f,t,v,_=system(corpus,{run:1.0})
        local[domain]=solve(f/scale,t,v,ridge)
    return dict(scale=scale.tolist(),shared=shared,residual=residual,local=local)


def capture(bot,v,a,i):
    if a.kind in point.KINDS:
        p=point.capture(bot,v,a,i).get(a.kind+"/natural")
        return ("point",p) if p is not None else (None,None)
    p=pre.capture(bot,v,a,i)
    return ("economy",p) if p is not None else (None,None)


def census(keys):
    s=core.source(*keys)
    seen={}
    for i in range(20000):
        if s.game.winner is not None or len(seen)==2:
            return {**dict(zip(base.fw.KEYS,keys,strict=True)),"menus":seen}
        b,v=s.decision()
        guard=locked(b)
        a=b.choose(v)
        if v.seat==keys[2] and not guard and not locked(b):
            domain,p=capture(b,v,a,i)
            if p is not None:
                seen.setdefault(domain,p)
        s.advance(a)
    raise RuntimeError("Unfinished natural game")


def jobs():
    return [(SEED+i,i%6,j,s) for i in range(BOARDS) for j in range(4) for s in (False,True)]


def coverage(rows):
    return {d:{str(int(s)):len({r["seed"] for r in rows if r["strict"]==s and d in r["menus"]})
               for s in (False,True)} for d in DOMAINS}


def select(rows):
    picks=[]
    for strict in (False,True):
        used=set()
        groups={d:[r for r in rows if r["strict"]==strict and d in r["menus"]] for d in DOMAINS}
        for d in sorted(groups,key=lambda d:(len({r["seed"] for r in groups[d]}),d)):
            c=Counter()
            for _ in range(QUOTA):
                eligible=[r for r in groups[d] if r["seed"] not in used]
                if not eligible:
                    return []
                def key(r):
                    f=tuple(a[0] for a in r["menus"][d]["actions"])
                    return (c["family",f],c["seat",r["seat"]]+c["order",r["order"]],
                            sha256(f'{d}/{r["seed"]}/{r["seat"]}/{strict}'.encode()).digest())
                r=min(eligible,key=key)
                p=r["menus"][d]
                c.update((("family",tuple(a[0] for a in p["actions"])),("seat",r["seat"]),("order",r["order"])))
                used.add(r["seed"])
                picks.append({**{k:r[k] for k in base.fw.KEYS},"domain":d,"position":p})
    return picks


def label(r):
    p=r["position"]
    s=core.source(*(r[k] for k in base.fw.KEYS))
    for i in range(p["step"]+1):
        b,v=s.decision()
        before=locked(b)
        a=b.choose(v)
        if i!=p["step"]:
            s.advance(a)
    opts=[Action(k,tuple(args)) for k,args in p["actions"]]
    if (v.seat!=r["seat"] or before or locked(b) or capture(b,v,a,i)!=(r["domain"],p)
        or not all(m in v.actions for m in opts)):
        raise ValueError("Protected legal menu mismatch")
    tapes=base.pairs.keys(r,TAPES)
    return dict(r,position=dict(p,tapes=tapes,outcomes=[
        [base.pairs.prior.branch(s,a,t,r["seat"]) for a in opts] for t in tapes]))


def metrics(rows,m):
    result={}
    for strict in (False,True):
        cells={}
        for d in DOMAINS:
            q=[r["position"] for r in rows if r["strict"]==strict and r["domain"]==d]
            x=np.stack([base.triple.inputs(p) for p in q])/m["scale"]
            scores=dict(local=x@m["local"][d],shared=x@m["shared"],
                        partial=np.concatenate((x,x*spin(d)),axis=-1)@m["residual"])
            mask={i for i,a in enumerate(scores["partial"]) if max(a)>=MARGIN}
            same={k:set(sorted(range(len(q)),key=lambda i:(-max(scores[k][i]),i))[:len(mask)])
                  for k in ("shared","local")}
            c=Counter()
            for i,p in enumerate(q):
                j={k:int(np.argmax(v[i]))+1 for k,v in scores.items()}
                picks=dict(natural=0,paid=1,wait=2,partial=j["partial"] if i in mask else 0)
                for k in same:
                    picks[k]=j[k] if max(scores[k][i])>=MARGIN else 0
                    picks[k+"_matched"]=j[k] if i in same[k] else 0
                    c["different_"+k]+=int(picks[k+"_matched"]!=picks["partial"])
                c["menus"]+=1
                for k,v in picks.items():
                    c[k+"_edits"]+=int(v!=0)
                for t,y in enumerate(p["outcomes"]):
                    c["tapes"]+=1
                    h="_first" if t<len(p["outcomes"])//2 else "_second"
                    for k,v in picks.items():
                        c[k]+=y[v][0]
                        c[k+h]+=y[v][0]
            cells[d]=dict(c)
        result[str(int(strict))]=cells
    return result


def gate(m):
    for cells in m.values():
        total=Counter()
        for c in cells.values():
            if c["partial"]<c["natural"]:
                return False
            total.update(c)
        if min(total[k] for k in ("partial_edits","different_local","different_shared"))<4:
            return False
        if total["partial"]<max(total[k] for k in ("natural","paid","wait","shared","local","shared_matched","local_matched"))+2:
            return False
        if any(total["partial"+h]<total["natural"+h] for h in ("_first","_second")):
            return False
    return True


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    p=a.output
    p.parent.mkdir(parents=True,exist_ok=True)
    init,pins,corpus=setup()
    m=fit(corpus)
    target=p.with_suffix(".model.json")
    save(target,m)
    report=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=SEED,boards=BOARDS,
                quota=QUOTA,tapes=TAPES,pins=pins,training_pins=PINS,weights=WEIGHT,
                fitting_menus={k:len(v) for k,v in corpus.items()},gate=False,
                files={"model":sha256(target.read_bytes()).hexdigest()})
    def raw(name,rows):
        report["files"][name]=core.write_raw(p.with_suffix(f".{name}.json.gz"),rows)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=init) as pool:
        rows=list(pool.map(census,jobs(),chunksize=3))
        fit_boards={r["seed"] for src in corpus.values() for r in src}
        if fit_boards&{r["seed"] for r in rows}:
            raise ValueError("Held board overlaps fitting archives")
        raw("hold-census",rows)
        report["coverage"]=coverage(rows)
        plan=select(rows)
        print(report["coverage"],len(plan),flush=True)
        if plan:
            labels=list(pool.map(label,plan))
            raw("hold-labels",labels)
            report["hold"]=metrics(labels,m)
            report["gate"]=gate(report["hold"])
    report["decision"]=("Queue prospective complete games" if report["gate"] else
                        "No advancement from terminal diagnostic" if "hold" in report else
                        "Insufficient independent held menus")
    save(p,report)


if __name__=="__main__":
    main()
