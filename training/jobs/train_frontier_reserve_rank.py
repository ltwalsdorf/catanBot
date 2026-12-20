"""Propose a legal move from joint two-roll point frontier, then learn when to use it."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
from functools import lru_cache

from board import NEIGHBORS, TOUCHES
from simulator import Action,COSTS,covers
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_cross_architecture_proposals as ref
import train_graph_proposal_strata as framework


SEED=45947000
BOARDS=78
BUCKETS=("reserves","denial")
QUOTA={"fit":8,"hold":6}
TAPES={"fit":8,"hold":12}
core=ref.core


def frontier(v,node):
    """Buildable unoccupied sites; opponent card composition is never consulted."""
    p=v.seat
    sites=[set(core.access(node.buildings,node.roads,j)) for j in range(4)]
    legal_rivals=[j for j in range(4) if j!=p and v.hand_sizes[j]>=4]
    def value(site):
        return sum(6-abs(7-v.board.numbers[t]) for t in TOUCHES[site] if v.board.numbers[t] and t!=v.robber)
    def best(group):
        return max((value(i) for i in group),default=0)
    own=sites[p]
    blocks=set().union(*(sites[j] for j in legal_rivals))
    worst=min([best(own),*(best(own-{z,*NEIGHBORS[z]}) for z in blocks)])
    return (best(own),worst,len(own),*(
        best(sites[j]) if j in legal_rivals else 0 for j in range(4)))


def capture(bot,v,a,step):
    if (v.phase!="main" or v.offer is not None or max(v.scores)>=9 or not 3<=v.scores[v.seat]<=7
            or a not in v.actions or a.kind not in core.KINDS or a.kind in ("settlement","city")):
        return {}
    values={b:bot.score(v,b) for b in v.actions if b.kind in core.KINDS}
    if max(values.values())>=100:
        return {}
    legal=[b for b,z in values.items() if b!=a and z>=values[a]-10]
    if len(legal)<2:
        return {}
    root=core.initial(v)
    base=core.signature(v,a,root)
    sig={b:core.signature(v,b,root) for b in legal}
    legal=[b for b in legal if sig[b][0]<10]
    if not legal or base[0]>=10:
        return {}
    # Endpoint changes within a kind are legal too; the score arm sees the same menu.
    top=max(legal,key=lambda b:(values[b],b.kind,b.args))
    def state(b):
        return root if b.kind=="end" else core.pay(v,root,b)
    src=frontier(v,state(a))
    scorefront=frontier(v,state(top))
    h=[v.turn/100,v.scores[v.seat]/10,max(s for j,s in enumerate(v.scores) if j!=v.seat)/10,
       base[1],sum(v.hand)/12]
    res={}
    candidates=[(b,frontier(v,state(b))) for b in legal if b.kind in ("road","settlement") and b!=top]
    for k,i in (("reserves",1),("denial",3)):
        def merit(f):
            if i==1:
                return f[i]
            return -sum(f[3:])
        m=max(merit(src),merit(scorefront))
        feasible=[(b,f) for b,f in candidates if merit(f)>m]
        if not feasible:
            continue
        b,f=max(feasible,key=lambda s:(merit(s[1]),values[s[0]],s[0].kind,s[0].args))
        def features(act,front):
            return [*h,*(x-y for x,y in zip(sig[act],base,strict=True)),
                    *(int(act.kind==j)-int(a.kind==j) for j in core.KINDS),
                    (values[act]-values[a])/10,
                    *((x-y)/12 for x,y in zip(front[:3],src[:3],strict=True)),
                    (sum(front[3:])-sum(src[3:]))/12]
        res[k]=dict(step=step,turn=v.turn,actions=[core.packed(t) for t in (a,top,b)],
                    x=[features(top,scorefront),features(b,f)],front=[list(t) for t in (src,scorefront,f)])
        candidates=[(act,rank) for act,rank in candidates if act!=b]
    return res


def census(keys):
    s=core.source(*keys)
    found={}
    for i in range(20000):
        if s.game.winner is not None or len(found)==len(BUCKETS):
            return {**dict(zip(ref.KEYS,keys,strict=True)),"menus":found}
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and not guard and not locked(bot):
            for k,p in capture(bot,v,a,i).items():
                found.setdefault(k,p)
        s.advance(a)
    raise ValueError("Unfinished source")


def label(job):
    r,n=job
    s=core.source(*(r[k] for k in ref.KEYS))
    p=r["position"]
    for i in range(p["step"]+1):
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if i!=p["step"]:
            s.advance(a)
    if v.seat!=r["seat"] or guard or locked(bot) or capture(bot,v,a,i).get(r["bucket"])!=p:
        raise ValueError("Failed exact settlement-frontier replay")
    options=[Action(k,tuple(args)) for k,args in p["actions"]]
    key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(key*16,key*16+n))
    outcomes=[[branch(s,m,t,r["seat"]) for m in options] for t in tapes]
    return {**r,"position":{**p,"tapes":tapes,"rollouts":outcomes}}


def setup():
    init,pins=framework.setup()
    pins["framework"]=pins.pop("job")
    pins["job"]=sha256(Path(__file__).read_bytes()).hexdigest()
    return init,pins


def configure():
    framework.SEED=SEED
    framework.BOARDS=BOARDS
    framework.BUCKETS=BUCKETS
    framework.QUOTA=QUOTA


def renamed(m):
    def cell(c):
        # Shared control metrics use historic Graph names; this arm has no Graph adviser.
        return {k.replace("graph","frontier"):v for k,v in c.items()}
    return {k:dict(total=cell(x["total"]),cells={b:cell(c) for b,c in x["cells"].items()})
            for k,x in m.items()}


def main():
    configure()
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    path=a.output
    path.parent.mkdir(parents=True,exist_ok=True)
    init,pins=setup()
    out=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
             boards=BOARDS,seed=SEED,quota=QUOTA,tapes=TAPES,files={},coverage={},pins=pins,gate=False)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            rows=list(pool.map(census,framework.jobs(fold),chunksize=2))
            out["files"][fold+"_census"]=core.write_raw(path.with_suffix(f".{fold}-census.json.gz"),rows)
            out["coverage"][fold]=framework.coverage(rows)
            selection=framework.select(rows,fold)
            print(fold,out["coverage"][fold],"selected",len(selection),flush=True)
            if not selection:
                out["decision"]=f"{fold}: insufficient independent opportunities"
                break
            data=list(pool.map(label,((r,TAPES[fold]) for r in selection),chunksize=1))
            out["files"][fold+"_labels"]=core.write_raw(path.with_suffix(f".{fold}-labels.json.gz"),data)
            if fold=="fit":
                model=ref.fit_heads(data)
                p=path.with_suffix(".model.json")
                save(p,model)
                out["files"]["model"]=sha256(p.read_bytes()).hexdigest()
            m=framework.metrics(data,model)
            out[fold]=renamed(m)
            print(fold,out[fold],flush=True)
            if fold=="hold":
                out["gate"]=framework.gate(m)
                out["decision"]="Queue 1,008-game prospective comparison" if out["gate"] else "No advancement from paired diagnostic"
    save(path,out)


if __name__=="__main__":
    main()
