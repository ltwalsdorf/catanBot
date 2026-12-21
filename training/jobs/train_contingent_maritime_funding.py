"""Fit economic move rankers using roll-contingent legal maritime funding."""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from board import TILES
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

from simulator import Action,COSTS,bank_rate
from planning_certified_finish import advance,score,certificate
from train_expert_disagreement import fit,locked,predict
from train_planning_v2 import save
from train_recent_pooled_economic_rank import memory,dice,sampled_future
import train_graph_proposal_strata as fw

core=fw.ref.core
KEYS=fw.KEYS
SEED=49947000
BOARDS=60
QUOTA={"fit":14,"hold":12}
TAPES={"fit":8,"hold":8}
MARGIN=.04


KINDS=("road","bank","buy","end","city","settlement")
EXCHANGES=tuple((g,t) for g in range(5) for t in range(5) if g!=t)
ROLLS=tuple((r,6-abs(r-7)) for r in range(2,13) if r!=7)


def payout(board,state,robber,roll,seat):
    claims=[[0]*5 for _ in range(4)]
    for i,n in enumerate(board.numbers):
        if i!=robber and n==roll:
            for v in TILES[i]:
                if state.buildings[v] is not None:
                    j,level=state.buildings[v]
                    claims[j][board.resources[i]]+=level
    for r,stock in enumerate(state.bank):
        positive=sum(c[r]>0 for c in claims)
        if sum(c[r] for c in claims)>stock:
            for c in claims:
                c[r]=min(c[r],stock) if positive==1 else 0
    hand=tuple(c+d for c,d in zip(state.hand,claims[seat],strict=True))
    bank=tuple(c-sum(v[i] for v in claims) for i,c in enumerate(state.bank))
    return hand,bank


def option_counts(scenarios, rates, costs):
    fixed=[0]*len(EXCHANGES)
    direct=adaptive=0
    for w,hand,stock in scenarios:
        if any(all(n>=k for n,k in zip(hand,c,strict=True)) for c in costs):
            direct+=w
            adaptive+=w
            for i in range(len(fixed)):
                fixed[i]+=w
            continue
        legal=[]
        for i,(g,t) in enumerate(EXCHANGES):
            rate=rates[g]
            if hand[g]<rate or not stock[t]:
                continue
            if any(all(hand[k]+int(k==t)-rate*int(k==g)>=n for k,n in enumerate(c)) for c in costs):
                fixed[i]+=w
                legal.append(i)
        adaptive+=w*bool(legal)
    return direct,max(fixed,default=direct),adaptive


def fund(v,state):
    p=v.seat
    costs=[]
    if (p,1) in state.buildings and state.buildings.count((p,2))<4:
        costs.append(COSTS["city"])
    if state.buildings.count((p,1))<5 and core.access(state.buildings,state.roads,p):
        costs.append(COSTS["settlement"])
    if not costs:
        return (0,0,0)
    rates=tuple(bank_rate(v.board.ports,state.buildings,p,r) for r in range(5))
    return option_counts(((w,*payout(v.board,state,v.robber,r,p)) for r,w in ROLLS),rates,costs)


def after(v,root,a):
    if a.kind=="end":
        return root
    if a.kind=="buy":
        # Ignore the hidden draw; account only for the known payment.
        cost=COSTS["buy"]
        return replace(root,hand=tuple(n-k for n,k in zip(root.hand,cost,strict=True)),
                       bank=tuple(n+k for n,k in zip(root.bank,cost,strict=True)))
    return advance(root,v.seat,v.board,a)


def capture(bot,v,a,i):
    p=v.seat
    if (a.kind not in KINDS or v.offer is not None or v.phase!="main" or
        not 4<=v.scores[p]<=8 or a not in v.actions):
        return None
    root=core.initial(v)
    qa=bot.score(v,a)
    if qa>=100 or certificate(v):
        return None
    one=after(v,root,a)
    if score(one,p)>=10 or root.road_holder!=one.road_holder:
        return None
    u,f,g=fund(v,one)
    candidates=[]
    for k in KINDS:
        if k==a.kind:
            continue
        pool=sorted(((bot.score(v,b),b) for b in v.actions if b.kind==k),
                    key=lambda s:(-s[0],s[1].args))
        for qb,b in pool[:2]:
            if qb>=100 or qb<qa-8:
                continue
            two=after(v,root,b)
            if score(two,p)>=10 or two.road_holder!=root.road_holder:
                continue
            ub,fb,gb=fund(v,two)
            if gb>g and gb-fb>g-f:
                candidates.append((gb-g,gb-fb,qb,b.kind,b.args,b,two,ub,fb,gb))
    if not candidates:
        return None
    _,_,qb,_,_,b,two,ub,fb,gb=max(candidates,key=lambda q:q[:5])
    prefix=[v.turn/100,v.scores[p]/10,max(v.scores)/10,sum(v.hand)/12,(qb-qa)/8,
            score(two,p)-score(one,p),(sum(two.hand)-sum(one.hand))/5,
            u/30,f/30,(ub-u)/30,(fb-f)/30,
            *(int(b.kind==k)-int(a.kind==k) for k in KINDS)]
    ext=[g/30,(gb-g)/30,(g-f)/30,((gb-fb)-(g-f))/30]
    return dict(step=i,turn=v.turn,actions=[[m.kind,list(m.args)] for m in (a,b)],
                funding=[[u,f,g],[ub,fb,gb]],x=prefix,extended=prefix+ext)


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


def fit_heads(data):
    ext=[{"position":dict(r["position"],x=r["position"]["extended"])} for r in data]
    return dict(base=fit(data),contingent=fit(ext))


def metrics(data,heads):
    result={}
    for strict in (False,True):
        p=[r["position"] for r in data if r["strict"]==strict]
        base=[predict(heads["base"],x["x"]) for x in p]
        use={i for i,x in enumerate(p) if predict(heads["contingent"],x["extended"])>=MARGIN}
        matched=set(sorted(range(len(p)),key=lambda i:(-base[i],i))[:len(use)])
        c=Counter()
        for i,x in enumerate(p):
            c["diff_matched"]+=int((i in use)!=(i in matched))
            pick=dict(anchor=False,always=True,base=base[i]>=MARGIN,contingent=i in use,matched=i in matched)
            c["menus"]+=1
            for k,b in pick.items():
                c[k+"_edits"]+=int(b)
            for j,y in enumerate(x["rollouts"]):
                c["pairs"]+=1
                known=all(z[2] is not None for z in y)
                c["structural_pairs"]+=int(known)
                for k,b in pick.items():
                    c[k]+=y[int(b)][0]
                    if known:
                        c[k+"_built"]+=y[int(b)][2]
                c["contingent_"+("first" if j<len(x["rollouts"])//2 else "second")]+=y[int(pick["contingent"])][0]-y[0][0]
        result[str(int(strict))]=dict(c)
    return result


def gate(m):
    return all(c["contingent_edits"]>=4 and c["diff_matched"]>=2 and c["contingent"]>=max(c[k] for k in ("anchor","always","base","matched"))+2
               and min(c["contingent_first"],c["contingent_second"])>=0 for c in m.values())


def configure():
    fw.SEED=SEED
    fw.BOARDS=BOARDS
    fw.BUCKETS=("economic",)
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
