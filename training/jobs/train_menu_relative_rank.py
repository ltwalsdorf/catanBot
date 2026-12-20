"""Fit alternative-vs-alternative preferences from matched three-action menus."""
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

SEED=47447000
BOARDS=60
QUOTA={"fit":8,"hold":6}
TAPES={"fit":6,"hold":8}
KEYS=("seed","order","seat","strict")
STAGES=("four-five","six-seven")
KINDS=("road","buy","bank","end")
MARGIN=.045
ARMS=("anchor","top","runner","anchored","matched","pairwise")


def menu(bot,v,a,i,seen):
    j=v.seat
    score=v.scores[j]
    if (v.phase!="main" or v.offer is not None or max(v.scores)>=9
            or not 4<=score<=7 or a.kind not in KINDS or a not in v.actions
            or any(m.kind in ("city","settlement") for m in v.actions)):
        return {}
    st=STAGES[int(score>=6)]
    legal=[m for m in v.actions if m.kind in KINDS]
    if len({m.kind for m in legal})<3:
        return {}
    value={m:bot.score(v,m) for m in legal}
    if max(value.values())>=100:
        return {}
    others=[]
    for k in KINDS:
        if k==a.kind:
            continue
        b=max((m for m in legal if m.kind==k),key=lambda m:(value[m],m.args),default=None)
        if b is not None and value[b]>=value[a]-8:
            others.append(b)
    others.sort(key=lambda m:(value[m],m.kind,m.args),reverse=True)
    if len(others)<2:
        return {}
    options=[a,*others[:2]]
    key=st+":"+"/".join(m.kind for m in options)
    if key in seen:
        return {}
    root=core.initial(v)
    sx=[core.signature(v,m,root) for m in options]
    if any(z[0]!=sx[0][0] or z[0]>=10 for z in sx):
        return {}
    own,rival=score,max(x for k,x in enumerate(v.scores) if k!=j)
    # Per-action utilities share one intercept-free model so differences are antisymmetric.
    feats=[]
    for m,z in zip(options,sx,strict=True):
        u=[*(x-y for x,y in zip(z[1:],sx[0][1:],strict=True)),
           *(int(m.kind==k) for k in KINDS),(value[m]-value[a])/10]
        h=[(own-5.5)/3,(own-rival)/4,v.turn/100]
        feats.append([*u,*(t*s for t in h for s in u)])
    return {key:dict(key=key,stage=st,step=i,turn=v.turn,actions=[core.packed(m) for m in options],x=feats)}


def jobs(fold):
    return [(SEED+2000*(fold=="hold")+i,i%6,j,s) for i in range(BOARDS)
            for j in range(4) for s in (False,True)]


def census(keys):
    s=core.source(*keys)
    found={}
    for i in range(20000):
        if s.game.winner is not None:
            return {**dict(zip(KEYS,keys,strict=True)),"menus":found}
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and not guard and not locked(bot):
            found.update(menu(bot,v,a,i,found))
        s.advance(a)
    raise ValueError("Unfinished source")


def coverage(rows):
    return {str(int(s)):{st:dict(menus=sum(sum(p["stage"]==st for p in r["menus"].values())
                                             for r in rows if r["strict"]==s),
                                 boards=len({r["seed"] for r in rows if r["strict"]==s
                                             and any(p["stage"]==st for p in r["menus"].values())}))
                          for st in STAGES} for s in (False,True)}


def select(rows,fold):
    out=[]
    for strict in (False,True):
        boards=set()
        # More selective score stage first; no outcome-driven balancing.
        for st in reversed(STAGES):
            pool=[(r,q) for r in rows if r["strict"]==strict
                  for q in r["menus"].values() if q["stage"]==st]
            seen=Counter()
            for _ in range(QUOTA[fold]):
                can=[(r,q) for r,q in pool if r["seed"] not in boards]
                if not can:
                    return []
                def rank(pair):
                    r,q=pair
                    return (seen[q["key"]],seen["seat",r["seat"]]+seen["order",r["order"]],
                            sha256(f'{r["seed"]}/{r["seat"]}/{q["key"]}'.encode()).digest())
                r,q=min(can,key=rank)
                boards.add(r["seed"])
                seen.update([q["key"],("seat",r["seat"]),("order",r["order"])])
                out.append({**{k:r[k] for k in KEYS},"position":q})
    return out


def tapes(r,n):
    key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+r["position"]["step"]
    return list(range(key*16,key*16+n))


def label(job):
    r,n=job
    s=core.source(*(r[k] for k in KEYS))
    p=r["position"]
    for i in range(p["step"]+1):
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if i!=p["step"]:
            s.advance(a)
    if v.seat!=r["seat"] or guard or locked(bot) or menu(bot,v,a,i,{}).get(p["key"])!=p:
        raise ValueError("Exact three-way menu failed replay")
    options=[Action(k,tuple(args)) for k,args in p["actions"]]
    keys=tapes(r,n)
    result=[[branch(s,m,t,r["seat"]) for m in options] for t in keys]
    return {**r,"position":{**p,"tapes":keys,"rollouts":result}}


def contrasts(position,edges):
    x=np.asarray(position["x"])
    y=np.asarray(position["rollouts"])[:,:,0].mean(axis=0)
    return [(x[b]-x[a],float(y[b]-y[a])) for a,b in edges]


def fit_models(rows):
    pp=[r["position"] for r in rows]
    anchor=((0,1),(0,2))
    all_edges=(*anchor,(1,2))
    x=np.asarray([x for p in pp for x,_ in contrasts(p,anchor)])
    scale=np.maximum(.15,np.sqrt(np.square(x).mean(axis=0)))
    models={}
    for name,edges in (("anchored",anchor),("pairwise",all_edges)):
        pairs=[(x/scale,y) for p in pp for x,y in contrasts(p,edges)]
        u,y=map(np.asarray,zip(*pairs,strict=True))
        # Equal total loss weight per menu for the two fitting protocols.
        w=np.linalg.solve(u.T@u/len(u)+.45*np.eye(u.shape[1]),u.T@y/len(u))
        models[name]=w.tolist()
    return dict(scale=scale.tolist(),weights=models)


def scores(p,m,h):
    x=np.asarray(p["x"])
    return (x-x[0])/np.asarray(m["scale"])@m["weights"][h]


def picked(s):
    j=max((1,2),key=lambda k:(s[k],-k))
    return j if s[j]>=MARGIN else 0


def metrics(rows,m):
    out={}
    for strict in (False,True):
        sample=[r["position"] for r in rows if r["strict"]==strict]
        sa=[scores(p,m,"anchored") for p in sample]
        sb=[scores(p,m,"pairwise") for p in sample]
        pa,pb=map(lambda g:list(map(picked,g)),(sa,sb))
        # Compare alternative ranking with the same number of departures from natural.
        ranking=sorted(range(len(sample)),key=lambda j:(-max(sa[j][1:]),j))
        chosen=set(ranking[:sum(i!=0 for i in pb)])
        c=Counter()
        for i,p in enumerate(sample):
            matched=max((1,2),key=lambda j:(sa[i][j],-j)) if i in chosen else 0
            c["menus"]+=1
            c["tapes"]+=len(p["rollouts"])
            c["different_from_matched"]+=int(matched!=pb[i])
            c["different_alternative"]+=int(matched!=pb[i] and matched!=0 and pb[i]!=0)
            for arm,j in zip(ARMS,(0,1,2,pa[i],matched,pb[i]),strict=True):
                c[arm+"_edits"]+=int(j!=0)
                for k,results in enumerate(p["rollouts"]):
                    c[arm]+=results[j][0]
                    c[arm+("_first" if k<len(p["rollouts"])//2 else "_second")]+=results[j][0]-results[0][0]
        out[str(int(strict))]=dict(c)
    return out


def gate(m):
    return all(c["different_alternative"]>=2 and c["pairwise"]>=max(c[k] for k in ARMS[:-1])+2
               and min(c["pairwise_first"],c["pairwise_second"])>=0 for c in m.values())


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
    init,pins=setup()
    p=a.output
    report=dict(seed=SEED,boards=BOARDS,quota=QUOTA,tapes=TAPES,files={},coverage={},gate=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),pins=pins)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            rows=list(pool.map(census,jobs(fold),chunksize=2))
            report["files"][fold+"_census"]=core.write_raw(p.with_suffix(f".{fold}-census.json.gz"),rows)
            report["coverage"][fold]=coverage(rows)
            picked_rows=select(rows,fold)
            print(fold,report["coverage"][fold],"selected",len(picked_rows),flush=True)
            if not picked_rows:
                report["decision"]=f"{fold}: insufficient stage coverage"
                break
            labels=list(pool.map(label,((r,TAPES[fold]) for r in picked_rows),chunksize=1))
            report["files"][fold+"_labels"]=core.write_raw(p.with_suffix(f".{fold}-labels.json.gz"),labels)
            if fold=="fit":
                model=fit_models(labels)
                mp=p.with_suffix(".model.json")
                save(mp,model)
                report["files"]["model"]=sha256(mp.read_bytes()).hexdigest()
            report[fold]=metrics(labels,model)
            print(fold,report[fold],flush=True)
            if fold=="hold":
                report["gate"]=gate(report[fold])
                report["decision"]="Queue fresh 1008-game prospective comparison" if report["gate"] else "No advancement"
    save(p,report)


if __name__=="__main__":
    main()
