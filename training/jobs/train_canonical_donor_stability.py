"""Replay fitting-only legal economic archives into a canonical paired ranker."""
import argparse
from collections import Counter
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

from simulator import Action,COSTS
import gzip,json
import numpy as np
import train_contingent_maritime_funding as maritime
from planning_certified_finish import score,certificate
from train_expert_disagreement import fit,locked,predict
from train_planning_v2 import save
from train_recent_pooled_economic_rank import memory,dice,sampled_future
import train_graph_proposal_strata as fw

core=fw.ref.core
KEYS=fw.KEYS
SEED=50147000
BOARDS=66
QUOTA={"fit":18,"hold":14}
TAPES={"fit":8,"hold":8}
MARGIN=.04


KINDS=("road","bank","buy","end","city","settlement")
FRESH=KINDS[:4]
DONORS={
    455:"e2986c3b90cd1780d058be3c6958576d9cc3cb01b6d4016bc365393807ff9a4c",
    479:"c30b362be57498218db283181cbea60da3820258058090e6a9ce2adcc051b804",
    480:"a4c7fe27c144d2e95f3afe0c1a9ad8098c01bf4a3af098576a3b67d8caca3040",
}


def feature(bot,v,a,b):
    p=v.seat
    root=core.initial(v)
    first,second=(maritime.after(v,root,m) for m in (a,b))
    if v.seat!=p or any(m not in v.actions or m.kind not in KINDS for m in (a,b)):
        raise ValueError("Illegal replay contrast")
    return [v.turn/100,v.scores[p]/10,max(v.scores[j] for j in range(4) if j!=p)/10,
            sum(v.hand)/12,(bot.score(v,b)-bot.score(v,a))/8,
            (score(second,p)-score(first,p))/2,(sum(second.hand)-sum(first.hand))/5,
            *(int(b.kind==k)-int(a.kind==k) for k in KINDS),
            *((y-x)/4 for x,y in zip(first.hand,second.hand,strict=True)),
            *(((core.min_deficit(first.hand,COSTS[k])-core.min_deficit(second.hand,COSTS[k]))/5)
              for k in ("city","settlement","road","buy")),
            (len(core.access(second.buildings,second.roads,p))-len(core.access(first.buildings,first.roads,p)))/5]


def capture(bot,v,a,i):
    if (v.phase!="main" or v.offer is not None or a.kind not in FRESH or a not in v.actions
        or not 4<=v.scores[v.seat]<=7 or any(m.kind in KINDS[4:] for m in v.actions)):
        return None
    opts=[m for m in v.actions if m.kind in FRESH and m.kind!=a.kind]
    if not opts or bot.score(v,a)>=100 or certificate(v):
        return None
    qb,b=max(((bot.score(v,m),m) for m in opts),key=lambda q:(q[0],q[1].kind,q[1].args))
    if not bot.score(v,a)-8<=qb<100:
        return None
    return dict(step=i,turn=v.turn,actions=[[m.kind,list(m.args)] for m in (a,b)],x=feature(bot,v,a,b))


def read_donors():
    data=[]
    boards=set()
    for n,want in DONORS.items():
        f=Path(f"experiments/challengers/{n}/paired.fit-labels.json.gz").read_bytes()
        if sha256(f).hexdigest()!=want:
            raise ValueError("Fitting-only donor pin mismatch")
        rows=json.loads(gzip.decompress(f))
        new={r["seed"] for r in rows}
        if not rows or boards&new or new & set(range(SEED,SEED+2000+BOARDS)):
            raise ValueError("Donor and fresh boards must be disjoint")
        boards.update(new)
        data.extend((n,r) for r in rows)
    return data


def replay_donor(item):
    n,r=item
    p=r["position"]
    s=core.source(*(r[k] for k in KEYS))
    for i in range(p["step"]+1):
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if i<p["step"]:
            s.advance(a)
    modes=[Action(k,tuple(z)) for k,z in p["actions"]]
    if (v.seat!=r["seat"] or v.turn!=p["turn"] or guard or locked(bot)
        or a!=modes[0] or any(m not in v.actions for m in modes)):
        raise ValueError(f"Changed donor prefix {n} {r['seed']}")
    entries=[]
    for j,b in enumerate(modes[1:],1):
        outcomes=[[pair[0][:2],pair[j][:2]] for pair in p["rollouts"]]
        entries.append(dict(source=n,seed=r["seed"],strict=r["strict"],seat=r["seat"],
                            order=r["order"],step=p["step"],contrast=j,weight=1/(len(modes)-1),
                            position=dict(x=feature(bot,v,a,b),rollouts=outcomes,
                                          actions=[p["actions"][0],p["actions"][j]])))
    return entries


def census(keys):
    s=core.source(*keys)
    p=None
    for i in range(20000):
        if s.game.winner is not None:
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
        raise ValueError("Unfinished census")
    return {**dict(zip(KEYS,keys,strict=True)),"menus":{"economic":p} if p else {}}


def structural(g,p):
    return sum(b[1] for b in g.buildings if b and b[0]==p)


def branch(sim,a,key,p):
    s=deepcopy(sim,memory(sim))
    g=s.game
    g.dice=dice(key^0xB3D621)
    sampled_future(g,key^0xB3D6C5)
    limit=g.turn+12
    initial=structural(g,p)
    saved=None
    g.validate(a)
    s.advance(a)
    for _ in range(20000):
        if g.winner is not None:
            built=saved if saved is not None else (1 if structural(g,p)>initial else None)
            return [int(g.winner==p),g.turn,built]
        if saved is None and g.turn>=limit:
            saved=int(structural(g,p)>initial)
        bot,v=s.decision()
        s.advance(bot.choose(v))
    raise ValueError("Unfinished rollout")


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
    k=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(k*16,k*16+n))
    outcomes=[[branch(s,m,x,r["seat"]) for m in opts] for x in tapes]
    return dict(r,position=dict(p,tapes=tapes,rollouts=outcomes))


def balanced(rows):
    cells=Counter()
    for r in rows:
        cells[r["source"],r["strict"]]+=r.get("weight",1.)
    weight=np.array([r.get("weight",1.)/cells[r["source"],r["strict"]] for r in rows])
    weight/=weight.sum()
    x=np.asarray([r["position"]["x"] for r in rows])
    y=np.asarray([np.mean([ab[1][0]-ab[0][0] for ab in r["position"]["rollouts"]]) for r in rows])
    center=weight@x
    scale=np.maximum(np.sqrt(weight@((x-center)**2)),.10)
    z=np.column_stack((np.ones(len(x)),(x-center)/scale))
    w=np.linalg.solve(z.T@(weight[:,None]*z)+np.diag([.05]+[.20]*x.shape[1]),z.T@(weight*y))
    return dict(center=center.tolist(),scale=scale.tolist(),weights=w.tolist(),n=len(rows))


def fit_heads(data,donors):
    local=[dict(r,source=0) for r in data]
    corpus=local+donors
    return dict(local=balanced(local),pool=balanced(corpus),
                left_out={str(n):balanced([r for r in corpus if r["source"]!=n]) for n in DONORS})


def metrics(data,heads):
    result={}
    for strict in (False,True):
        p=[r["position"] for r in data if r["strict"]==strict]
        local=[predict(heads["local"],x["x"]) for x in p]
        pool=[predict(heads["pool"],x["x"]) for x in p]
        use={i for i,x in enumerate(p) if pool[i]>=MARGIN and
             all(predict(h,x["x"])>0 for h in heads["left_out"].values())}
        matched=set(sorted(range(len(p)),key=lambda i:(-local[i],i))[:len(use)])
        counts=Counter()
        for i,x in enumerate(p):
            picks=dict(anchor=False,always=True,base=local[i]>=MARGIN,pool=pool[i]>=MARGIN,
                       stable=i in use,matched=i in matched)
            counts["different"]+=int((i in matched)!=(i in use))
            counts["menus"]+=1
            counts["unanimity_veto"]+=int(picks["pool"] and not picks["stable"])
            for k,b in picks.items():
                counts[k+"_edits"]+=int(b)
            for j,ab in enumerate(x["rollouts"]):
                counts["pairs"]+=1
                for k,b in picks.items():
                    counts[k]+=ab[int(b)][0]
                counts["stable_"+("first" if j<len(x["rollouts"])//2 else "second")]+=ab[int(picks["stable"])][0]-ab[0][0]
        result[str(int(strict))]=dict(counts)
    return result


def gate(m):
    return all(c["stable_edits"]>=4 and c["different"]>=2 and
               c["stable"]>=max(c[k] for k in ("anchor","always","base","pool","matched"))+2 and
               min(c["stable_first"],c["stable_second"])>=0 for c in m.values())


def configure():
    fw.SEED=SEED
    fw.BOARDS=BOARDS
    fw.BUCKETS=("economic",)
    fw.QUOTA=QUOTA


def setup():
    init,pins=fw.setup()
    pins["framework"]=pins.pop("job")
    pins["canonical_afterstate"]=sha256(Path(maritime.__file__).read_bytes()).hexdigest()
    pins["donor_fit_labels"]={str(n):h for n,h in DONORS.items()}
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
        donors=[r for group in pool.map(replay_donor,read_donors()) for r in group]
        out["donors"]=dict(boards=len({r["seed"] for r in donors}),contrasts=len(donors))
        out["files"]["donor"]=core.write_raw(p.with_suffix(".donor.json.gz"),donors)
        print("donor",out["donors"],flush=True)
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
                model=fit_heads(data,donors)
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
