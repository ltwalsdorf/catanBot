"""Learn a common bank-vs-wait contrast from both incumbent choice directions."""
import argparse
from collections import Counter
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

from simulator import Action,COSTS,bank_rate
from planning_certified_finish import advance,certificate
from planning_v2 import production
from train_expert_disagreement import fit,locked,predict
from train_planning_v2 import save
from train_recent_pooled_economic_rank import memory,dice,sampled_future
import train_graph_proposal_strata as fw

core=fw.ref.core
KEYS=fw.KEYS
SEED=50247000
BOARDS=84
QUOTA={"fit":12,"hold":10}
TAPES={"fit":8,"hold":8}
MARGIN=.04


KINDS=("bank","end")


def capture(bot,v,a,i):
    p=v.seat
    if (v.phase!="main" or v.offer is not None or a.kind not in KINDS or a not in v.actions
        or not 4<=v.scores[p]<=8 or any(m.kind in ("city","settlement") for m in v.actions)):
        return None
    opts=[m for m in v.actions if m.kind=="bank"]
    wait=Action("end")
    if not opts or wait not in v.actions or certificate(v):
        return None
    b=a if a.kind=="bank" else max(opts,key=lambda m:(bot.score(v,m),m.args))
    q=bot.score(v,b)
    w=bot.score(v,wait)
    if max(q,w)>=100 or abs(q-w)>10:
        return None
    root=core.initial(v)
    post=advance(root,p,v.board,b)
    give,take=b.args
    rates=production(v.board,v.buildings,v.robber)[p]
    f=[v.turn/100,v.scores[p]/10,max(v.scores[j] for j in range(4) if j!=p)/10,
       sum(v.hand)/12,(q-w)/10,bank_rate(v.board.ports,v.buildings,p,give)/4,
       v.hand[give]/8,v.hand[take]/8,v.bank[take]/19,rates[give],rates[take],
       (sum(v.hand)>7 and sum(post.hand)<=7)*1.,
       len(core.access(v.buildings,v.roads,p))/5]
    f+=[(core.min_deficit(root.hand,COSTS[k])-core.min_deficit(post.hand,COSTS[k]))/4
        for k in ("city","settlement","road","buy")]
    alt=wait if a.kind=="bank" else b
    return dict(step=i,turn=v.turn,actions=[[m.kind,list(m.args)] for m in (a,alt)],
                orientation=-1 if a.kind=="bank" else 1,x=f)


def census(keys):
    s=core.source(*keys)
    seen={}
    for i in range(20000):
        if s.game.winner is not None or len(seen)==len(KINDS):
            return {**dict(zip(KEYS,keys,strict=True)),"menus":seen}
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and a.kind not in seen and not guard and not locked(bot):
            p=capture(bot,v,a,i)
            if p:
                seen[a.kind]=p
        s.advance(a)
    raise ValueError("Unfinished census")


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
    if v.seat!=r["seat"] or a.kind!=r["bucket"] or before or locked(bot) or capture(bot,v,a,i)!=p:
        raise ValueError("Wrong natural prefix")
    opts=[Action(k,tuple(z)) for k,z in p["actions"]]
    k=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(k*16,k*16+n))
    outcomes=[[branch(s,m,x,r["seat"]) for m in opts] for x in tapes]
    return dict(r,position=dict(p,tapes=tapes,rollouts=outcomes))


def aligned(r):
    p=r["position"]
    return {"position":dict(p,rollouts=[ab if p["orientation"]>0 else ab[::-1]
                                      for ab in p["rollouts"]])}


def fit_heads(data):
    base=[{"position":dict(r["position"],x=r["position"]["x"]+[r["position"]["orientation"]])} for r in data]
    return dict(base=fit(base),aligned=fit([aligned(r) for r in data]))


def metrics(data,heads):
    result={}
    for strict in (False,True):
        total=Counter()
        buckets={}
        for direction in KINDS:
            p=[r["position"] for r in data if r["strict"]==strict and r["bucket"]==direction]
            base=[predict(heads["base"],x["x"]+[x["orientation"]]) for x in p]
            use={i for i,x in enumerate(p) if x["orientation"]*predict(heads["aligned"],x["x"])>=MARGIN}
            matched=set(sorted(range(len(p)),key=lambda i:(-base[i],i))[:len(use)])
            c=Counter()
            for i,x in enumerate(p):
                c["diff_matched"]+=int((i in use)!=(i in matched))
                pick=dict(anchor=False,always=True,base=base[i]>=MARGIN,aligned=i in use,matched=i in matched)
                c["menus"]+=1
                for k,b in pick.items():
                    c[k+"_edits"]+=int(b)
                for j,y in enumerate(x["rollouts"]):
                    c["pairs"]+=1
                    for k,b in pick.items():
                        c[k]+=y[int(b)][0]
                    c["aligned_"+("first" if j<len(x["rollouts"])//2 else "second")]+=y[int(pick["aligned"])][0]-y[0][0]
            total.update(c)
            buckets[direction]=dict(c)
        result[str(int(strict))]={**total,"by_direction":buckets}
    return result


def gate(m):
    return all(c["aligned_edits"]>=4 and c["diff_matched"]>=2 and c["aligned"]>=max(c[k] for k in ("anchor","always","base","matched"))+2
               and min(c["aligned_first"],c["aligned_second"])>=0
               and all(s["aligned"]>=s["anchor"] for s in c["by_direction"].values()) for c in m.values())


def configure():
    fw.SEED=SEED
    fw.BOARDS=BOARDS
    fw.BUCKETS=KINDS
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
