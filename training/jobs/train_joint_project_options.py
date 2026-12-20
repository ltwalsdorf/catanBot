"""Fit a legal-move ranker from exact one-roll project option coverage."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
from itertools import combinations
from simulator import Action, COSTS, bank_rate
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
from train_project_menu_rank import rates
import train_cross_architecture_proposals as ref
import train_graph_proposal_strata as framework

SEED=47147000
BOARDS=72
BUCKETS=("options",)
QUOTA={"fit":16,"hold":12}
TAPES={"fit":6,"hold":8}
core=ref.core
PAID=("road","buy","bank","end")
GOALS=("city","settlement","buy")


def funded(hand,cost,left,rate):
    """0 unavailable, 1 after one maritime trade, 2 directly funded."""
    gap=[(i,x-y) for i,(x,y) in enumerate(zip(cost,hand,strict=True)) if x>y]
    if not gap:
        return 2
    if len(gap)!=1 or gap[0][1]!=1:
        return 0
    r=gap[0][0]
    return int(left[r]>0 and any(i!=r and hand[i]-cost[i]>=rate[i] for i in range(5)))


def option_counts(draws,hand,port,goals):
    """Count mutually exclusive rolls, including the option to fund a pair."""
    unions=points=pairs=0
    by_goal=[0,0,0]
    attainable=[(i,COSTS[k]) for i,k in enumerate(GOALS) if k in goals]
    combined=[tuple(x+y for x,y in zip(c,d,strict=True)) for (_,c),(_,d) in combinations(attainable,2)]
    for w,receipt,left in draws:
        hh=tuple(h+r for h,r in zip(hand,receipt,strict=True))
        paid=[(i,funded(hh,c,left,port)) for i,c in attainable]
        unions+=w*max((f for _,f in paid),default=0)
        points+=w*max((f for i,f in paid if i!=2),default=0)
        pairs+=w*max((funded(hh,c,left,port) for c in combined),default=0)
        for i,f in paid:
            by_goal[i]+=w*f
    return (unions,points,pairs,*by_goal)


def captures_for(v,node,action,cache):
    p=v.seat
    # Model only current public supply and a fixed next roll; not a turn forecast.
    goals=set()
    if (p,1) in node.buildings and node.buildings.count((p,2))<4:
        goals.add("city")
    if sum(x is not None and x==(p,1) for x in node.buildings)<5 and core.access(node.buildings,node.roads,p):
        goals.add("settlement")
    if v.development_remaining>int(action.kind=="buy"):
        goals.add("buy")
    bank=node.bank
    if bank not in cache:
        cache[bank]=tuple(rates(v,node))
    port=tuple(bank_rate(v.board.ports,node.buildings,p,r) for r in range(5))
    return option_counts(cache[bank],node.hand,port,goals)


def capture(bot,v,a,step):
    p=v.seat
    if (v.phase!="main" or v.offer is not None or max(v.scores)>=9 or not 3<=v.scores[p]<=7
            or a not in v.actions or a.kind not in PAID or any(z.kind in ("settlement","city") for z in v.actions)):
        return {}
    values={b:bot.score(v,b) for b in v.actions if b.kind in PAID}
    if max(values.values())>=100:
        return {}
    legal=[b for b,z in values.items() if b.kind!=a.kind and z>=values[a]-6]
    if len(legal)<2:
        return {}
    # Same allowed set for the baseline rank and the new proposals.
    def order(b):
        return values[b],b.kind,b.args
    top=max(legal,key=order)
    root=core.initial(v)
    node={b:(root if b.kind=="end" else core.pay(v,root,b)) for b in [a,*legal]}
    sig={b:core.signature(v,b,root) for b in node}
    if any(z[0]!=sig[a][0] or z[0]>=10 for z in sig.values()):
        return {}
    cache={}
    scores={b:captures_for(v,n,b,cache) for b,n in node.items()}
    def rank(t):
        # Avoid double-counting a lucky roll. Reward an actual second joint project.
        u,p,j,*g=t
        return u+p+j
    b=max((x for x in legal if x!=top),key=lambda x:(rank(scores[x]),order(x)))
    af,tf,bf=(scores[x] for x in (a,top,b))
    if rank(bf)<max(rank(af),rank(tf))+4:
        return {}
    if bf[1]+4<max(af[1],tf[1]):
        return {}
    h=[v.turn/100,v.scores[p]/10,max(s for j,s in enumerate(v.scores) if j!=p)/10,
       sig[a][1],sum(v.hand)/12]
    def features(m,f):
        return [*h,*(x-y for x,y in zip(sig[m],sig[a],strict=True)),
                *(int(m.kind==k)-int(a.kind==k) for k in core.KINDS),
                (values[m]-values[a])/10,*((x-y)/72 for x,y in zip(f,af,strict=True))]
    return {"options":dict(step=step,turn=v.turn,actions=[core.packed(m) for m in (a,top,b)],
                    x=[features(top,tf),features(b,bf)],front=[list(t) for t in (af,tf,bf)])}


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
        raise ValueError("Failed exact project option replay")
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
        return {k.replace("graph","options"):v for k,v in c.items()}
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
