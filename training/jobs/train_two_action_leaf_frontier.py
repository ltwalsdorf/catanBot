"""Fit cross-family economic rankers from explicit two-action public leaf portfolios."""
import argparse
from collections import Counter
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

from simulator import Action,COSTS,bank_rate
from planning_certified_finish import advance,score,steps
from planning_v2 import production
from train_expert_disagreement import fit,locked,predict
from train_planning_v2 import save
from train_recent_pooled_economic_rank import memory,dice,sampled_future
import train_graph_proposal_strata as fw

core=fw.ref.core
KEYS=fw.KEYS
SEED=49747000
BOARDS=60
QUOTA={"fit":14,"hold":12}
TAPES={"fit":8,"hold":8}
MARGIN=.04


KINDS=("road","bank","end")


def leaf(v,state):
    p=v.seat
    sites=core.access(state.buildings,state.roads,p)
    gen=production(v.board,state.buildings,v.robber)[p]
    real=[sum(gen),len(sites)/5.,sum(state.hand)/10.,score(state,p)/10]
    city=core.min_deficit(state.hand,COSTS["city"])/5 if ((p,1) in state.buildings and state.buildings.count((p,2))<4) else 1.
    settlement=core.min_deficit(state.hand,COSTS["settlement"])/4 if sites else 1.
    bank=sum(min(n,4)*(4-bank_rate(v.board.ports,state.buildings,p,j))
             for j,n in enumerate(state.hand))/20
    q=real[3]*10+.7*real[0]
    # City, expansion, and reserve utilities. All are scored on the
    # very same public successor, not three branch-specific hidden draws.
    return (q-.65*city+.15*real[2],q-.65*settlement+.4*real[1],q+.35*real[2]+.2*bank)


def portfolio(v,root,move):
    j=v.seat
    first=root if move.kind=="end" else advance(root,j,v.board,move)
    if score(first,j)>=10 or first.road_holder!=root.road_holder:
        return None
    after=[(None,leaf(v,first))]
    if move.kind!="end":
        for a in steps(first,j,v.board,bank=True):
            second=advance(first,j,v.board,a)
            if score(second,j)>=10:
                return None
            after.append((a,leaf(v,second)))
    cols=tuple(max(x[q] for _,x in after) for q in range(3))
    robust=max(((sum(x)-.85*sum(b-a for a,b in zip(x,cols,strict=True)),a,x)
                for a,x in after),key=lambda q:q[0])
    return dict(nominal=sum(leaf(v,first)), frontier=cols, choice=robust[1],
                regret=sum(b-a for a,b in zip(robust[2],cols,strict=True)),
                n=len(after), leaf=robust[2])


def capture(bot,v,a,i):
    p=v.seat
    if (a.kind not in KINDS or v.offer is not None or v.phase!="main" or
        not 4<=v.scores[p]<=7 or max(v.scores)>=9 or a not in v.actions or
        any(m.kind in ("city","settlement") for m in v.actions)):
        return None
    root=core.initial(v)
    score_a=bot.score(v,a)
    if score_a>=100:
        return None
    one=portfolio(v,root,a)
    if one is None:
        return None
    menu=[]
    for k in KINDS:
        if k==a.kind:
            continue
        pool=sorted((m for m in v.actions if m.kind==k),
                    key=lambda m:(-bot.score(v,m),m.args))[:3]
        for b in pool:
            q=bot.score(v,b)
            if q>=100 or q<score_a-6:
                continue
            two=portfolio(v,root,b)
            if two is None or two["choice"] is None:
                continue
            delta=sum(two["frontier"])-sum(one["frontier"])
            if delta>=.18:
                menu.append((delta,q,tuple(b.args),b,two))
    if not menu:
        return None
    delta,q,_,b,two=max(menu,key=lambda z:z[:3])
    nom=two["nominal"]-one["nominal"]
    prefix=[v.turn/100,v.scores[p]/10,max(v.scores)/10, sum(v.hand)/12,(q-score_a)/6,nom,
            *(int(b.kind==k)-int(a.kind==k) for k in KINDS)]
    x=prefix+[delta, (two["n"]-one["n"])/10]
    extra=[*(y-x for x,y in zip(one["frontier"],two["frontier"],strict=True)),
           two["regret"]-one["regret"],*(y-x for x,y in zip(one["leaf"],two["leaf"],strict=True))]
    pack=lambda m:[m.kind,list(m.args)] if m is not None else None
    return dict(step=i,turn=v.turn,actions=[pack(a),pack(b)],
                predicted_follow_up=[pack(one["choice"]),pack(two["choice"])],
                x=x,extended=x+extra)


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
    return dict(base=fit(data),frontier=fit(ext))


def metrics(data,heads):
    result={}
    for strict in (False,True):
        p=[r["position"] for r in data if r["strict"]==strict]
        base=[predict(heads["base"],x["x"]) for x in p]
        use={i for i,x in enumerate(p) if predict(heads["frontier"],x["extended"])>=MARGIN}
        matched=set(sorted(range(len(p)),key=lambda i:(-base[i],i))[:len(use)])
        c=Counter()
        for i,x in enumerate(p):
            c["diff_matched"]+=int((i in use)!=(i in matched))
            pick=dict(anchor=False,always=True,base=base[i]>=MARGIN,frontier=i in use,matched=i in matched)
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
                c["frontier_"+("first" if j<len(x["rollouts"])//2 else "second")]+=y[int(pick["frontier"])][0]-y[0][0]
        result[str(int(strict))]=dict(c)
    return result


def gate(m):
    return all(c["frontier_edits"]>=4 and c["diff_matched"]>=2 and c["frontier"]>=max(c[k] for k in ("anchor","always","base","matched"))+2
               and min(c["frontier_first"],c["frontier_second"])>=0 for c in m.values())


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
