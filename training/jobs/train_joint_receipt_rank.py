"""Propose a legal move from joint two-roll point funding, then learn when to use it."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
from functools import lru_cache

from board import TILES
from simulator import Action,COSTS,covers
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_cross_architecture_proposals as ref
import train_graph_proposal_strata as framework

SEED=45647000
BOARDS=60
BUCKETS=("investment","liquidity")
QUOTA={"fit":8,"hold":6}
TAPES={"fit":8,"hold":12}
DICE=tuple(zip(range(2,13),(1,2,3,4,5,6,5,4,3,2,1),strict=True))
core=ref.core


@lru_cache(maxsize=512)
def claims(board,buildings,robber):
    out=[[[0]*5 for _ in range(4)] for _ in DICE]
    for t,n in enumerate(board.numbers):
        if not n or t==robber:
            continue
        for v in TILES[t]:
            b=buildings[v]
            if b:
                out[n-2][b[0]][board.resources[t]]+=b[1]
    grouped=Counter()
    for (_,w),q in zip(DICE,out,strict=True):
        grouped[tuple(tuple(p) for p in q)]+=w
    return tuple(grouped.items())


def receipt(stock,asked,seat):
    own=[]
    left=[]
    for i,b in enumerate(stock):
        q=tuple(h[i] for h in asked)
        total=sum(q)
        if total<=b:
            own.append(q[seat])
            left.append(b-total)
        elif sum(x>0 for x in q)==1:
            own.append(min(b,q[seat]))
            left.append(0)
        else:
            own.append(0)
            left.append(b)
    return tuple(own),tuple(left)


def distribution(v,node):
    city=(v.seat,1) in node.buildings and node.buildings.count((v.seat,2))<4
    settlement=node.buildings.count((v.seat,1))<5 and bool(core.access(node.buildings,node.roads,v.seat))
    if not (city or settlement):
        return (0,0,0,0)
    q=claims(v.board,node.buildings,v.robber)
    one=two=c2=s2=0
    for r,w in q:
        gain,left=receipt(node.bank,r,v.seat)
        hand=tuple(a+b for a,b in zip(node.hand,gain,strict=True))
        one+=w*int(city and covers(hand,COSTS["city"]) or settlement and covers(hand,COSTS["settlement"]))
        for r2,u in q:
            g,_=receipt(left,r2,v.seat)
            h=tuple(a+b for a,b in zip(hand,g,strict=True))
            can_city=city and covers(h,COSTS["city"])
            can_settle=settlement and covers(h,COSTS["settlement"])
            c2+=w*u*can_city
            s2+=w*u*can_settle
            two+=w*u*int(can_city or can_settle)
    return one,two,c2,s2


def capture(bot,v,a,step):
    if (v.phase!="main" or v.offer is not None or max(v.scores)>=9 or not 3<=v.scores[v.seat]<=7
            or a.kind not in core.KINDS or a not in v.actions):
        return None
    legal=[b for b in v.actions if b.kind in core.KINDS]
    # Don't undo a funded point. Other choices are fair to compare.
    if a.kind in ("settlement","city"):
        return None
    other=[b for b in legal if b.kind!=a.kind]
    if len(other)<2:
        return None
    value={b:bot.score(v,b) for b in legal}
    if max(value.values())>=100:
        return None
    root=core.initial(v)
    av=core.signature(v,a,root)
    alternatives=[b for b in other if value[b]>=value[a]-10]
    if len(alternatives)<2:
        return None
    top=max(alternatives,key=lambda b:(value[b],b.kind,b.args))
    sig={b:core.signature(v,b,root) for b in (a,*alternatives)}
    if sig[top][0]>=10:
        return None
    usable=[b for b in alternatives if sig[b][0]<10]
    odds={b:distribution(v,root if b.kind=="end" else core.pay(v,root,b)) for b in (a,*usable)}
    # Credit a point already secured in this move before future funding.
    def merit(b):
        p1,p2,_,_=odds[b]
        return (sig[b][0]-av[0])*2592+p1*36+p2
    donor=max(usable,key=lambda b:(merit(b),value[b],b.kind,b.args),default=top)
    if donor==top or merit(donor)<=max(merit(a),merit(top)):
        return None
    head=[v.turn/100,v.scores[v.seat]/10,max(s for j,s in enumerate(v.scores) if j!=v.seat)/10,
          av[1],sum(v.hand)/12]
    x=[]
    for b in (top,donor):
        x.append([*head,*(y-z for y,z in zip(sig[b],av,strict=True)),
                  *(int(b.kind==k)-int(a.kind==k) for k in core.KINDS),(value[b]-value[a])/10,
                  *((u-w)/d for u,w,d in zip(odds[b],odds[a],(36,1296,1296,1296),strict=True))])
    return dict(step=step,turn=v.turn,actions=[core.packed(b) for b in (a,top,donor)],
                x=x,odds=[list(odds[b]) for b in (a,top,donor)])


def bucket(p):
    return "investment" if p["actions"][2][0] in ("city","settlement","road","buy") else "liquidity"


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
            p=capture(bot,v,a,i)
            if p:
                found.setdefault(bucket(p),p)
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
    if v.seat!=r["seat"] or guard or locked(bot) or capture(bot,v,a,i)!=p or bucket(p)!=r["bucket"]:
        raise ValueError("Failed exact legal replay")
    options=[Action(k,tuple(args)) for k,args in p["actions"]]
    key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(key*16,key*16+n))
    outcomes=[[branch(s,m,t,r["seat"]) for m in options] for t in tapes]
    return {**r,"position":{**p,"tapes":tapes,"rollouts":outcomes}}


def configure():
    framework.SEED=SEED
    framework.BOARDS=BOARDS
    framework.BUCKETS=BUCKETS
    framework.QUOTA=QUOTA


def renamed(m):
    def cell(c):
        # Shared control metrics use historic Graph names; this arm has no Graph adviser.
        return {k.replace("graph","funding"):v for k,v in c.items()}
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
    init,pins=framework.setup()
    pins["framework"]=pins.pop("job")
    pins["job"]=sha256(Path(__file__).read_bytes()).hexdigest()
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
