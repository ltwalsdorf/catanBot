"""Fit same-price, same-recipient domestic offers that avoid funding rivals via ports."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

from simulator import Action, COSTS, bank_rate, covers
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_point_trade_recipient_rank import branch
from train_joint_project_options import funded
from train_project_menu_rank import min_deficit
import train_cross_architecture_proposals as ref
import train_graph_proposal_strata as framework

SEED=47347000
BOARDS=84
BUCKETS=("port",)
QUOTA={"fit":14,"hold":10}
TAPES={"fit":6,"hold":8}
core=ref.core
POINTS=("city","settlement")


def available_goals(v,seat):
    pieces=[b[1] for b in v.buildings if b and b[0]==seat]
    return (("city",) if 1 in pieces and pieces.count(2)<4 else ())+(
        ("settlement",) if pieces.count(1)<5 and core.access(v.buildings,v.roads,seat) else ())


def impact(samples,give,bank,rates,goals):
    """Expected NEW direct or maritime funding after paying and then receiving a card."""
    direct=port=0.
    for hand,w,before in samples:
        after=tuple(h+g for h,g in zip(hand,give,strict=True))
        quality=max(funded(after,COSTS[g],bank,rates) for g in goals)
        direct+=w*(before<2 and quality==2)
        port+=w*(before==0 and quality==1)
    return round(direct,9),round(port,9)


def capture(bot,v,a,step):
    p=v.seat
    if (v.phase!="main" or v.offer is not None or a.kind!="offer" or Action("offer") not in v.actions
            or not 3<=v.scores[p]<=7 or max(v.scores)>=9
            or any(m.kind in POINTS for m in v.actions)):
        return {}
    rival,give,take=a.args
    if rival is None or sum(give)!=1 or sum(take)!=1 or v.scores[rival]<5:
        return {}
    goals=available_goals(v,rival)
    if not goals:
        return {}
    rr=[bank_rate(v.board.ports,v.buildings,rival,i) for i in range(5)]
    if min(rr)==4:
        return {}
    own=available_goals(v,p)
    if not own:
        return {}
    x,y=give.index(1),take.index(1)
    picks=[i for i,c in enumerate(v.hand) if c>0 and i!=y]
    if len(picks)<3 or x not in picks:
        return {}
    def bundle(i):
        return tuple(int(i==j) for j in range(5))
    def own_after(i):
        return tuple(h+int(j==y)-int(j==i) for j,h in enumerate(v.hand))
    shape=lambda h:tuple(min_deficit(h,COSTS[k]) for k in own)
    # Alternatives must be no worse for either focal point recipe (and not terminal).
    home=shape(own_after(x))
    picks=[i for i in picks if all(u<=z for u,z in zip(shape(own_after(i)),home,strict=True))]
    if len(picks)<3:
        return {}
    raw=bot.beliefs(rival)
    mass=sum(raw.values())
    s=[(tuple(h-t for h,t in zip(cards,take,strict=True)),w) for cards,w in sorted(raw.items())
       if covers(cards,take)]
    affordable=sum(w for _,w in s)
    if not mass or affordable<.15*mass:
        return {}
    if not affordable:
        return {}
    s=[(h,w/affordable,max(funded(h,COSTS[k],v.bank,rr) for k in goals)) for h,w in s]
    profiles={i:impact(s,bundle(i),v.bank,rr,goals) for i in picks}
    prices={i:bot.own_value(v,rival,bundle(i),take) for i in picks}
    # Keep nominal self-valuations positive so the control does not contain junk trades.
    legal=[i for i in picks if i!=x and prices[i]>0 and prices[i]>=prices[x]-.75]
    if len(legal)<2:
        return {}
    top=max(legal,key=lambda i:(prices[i],-i))
    def different(i):
        d,f=profiles[i]
        return all(f+.06<=profiles[j][1] and d<=profiles[j][0]+.02 for j in (x,top))
    candidates=[i for i in legal if i!=top and different(i)]
    if not candidates:
        return {}
    b=min(candidates,key=lambda i:(sum(profiles[i]),-prices[i],i))
    common=[v.turn/100,v.scores[p]/10,v.scores[rival]/10,sum(v.hand)/12,
            v.hand_sizes[rival]/12,affordable/mass,len(goals)/2]
    def features(i):
        return [*common,(prices[i]-prices[x])/10,
                *((t-z)/5 for t,z in zip(shape(own_after(i)),home,strict=True)),
                *(float(k in own) for k in POINTS),
                *(u-z for u,z in zip(profiles[i],profiles[x],strict=True)),
                (rr[i]-rr[x])/2,float(v.hand[i]>1)]
    # Fixed width even when a focal city or settlement route is unavailable.
    def padded(i):
        raw=features(i)
        return raw[:8]+[next(iter(raw[8+j:9+j]),0.) if j<len(own) else 0. for j in range(2)]+raw[8+len(own):]
    return {"port":dict(step=step,turn=v.turn,actions=[["offer",[rival,list(bundle(i)),list(take)]]
                        for i in (x,top,b)],x=[padded(top),padded(b)],
                        profiles=[list(profiles[i]) for i in (x,top,b)],
                        goal_gaps=[list(shape(own_after(i))) for i in (x,top,b)])}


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
        raise ValueError("Failed exact trade funding replay")
    options=[Action(k,(args[0],tuple(args[1]),tuple(args[2]))) for k,args in p["actions"]]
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
        return {k.replace("graph","port"):v for k,v in c.items()}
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
            out[fold+"_negotiations"]={str(int(strict)):{
                "exact":[sum(t[j][1] for r in data if r["strict"]==strict for t in r["position"]["rollouts"]) for j in range(3)],
                "built":[sum(t[j][3] for r in data if r["strict"]==strict for t in r["position"]["rollouts"]) for j in range(3)],
            } for strict in (False,True)}
            m=framework.metrics(data,model)
            out[fold]=renamed(m)
            print(fold,out[fold],flush=True)
            if fold=="hold":
                out["gate"]=framework.gate(m)
                out["decision"]="Queue 1,008-game prospective comparison" if out["gate"] else "No advancement from paired diagnostic"
    save(path,out)


if __name__=="__main__":
    main()
