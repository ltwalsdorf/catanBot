"""Fit equal-cost road choices from unavoidable unbuilt route edges."""
import argparse
from collections import Counter
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

from simulator import Action,available_road_sites
from board import TOUCHES
from functools import lru_cache
from planning_certified_finish import advance,score,certificate
from train_expert_disagreement import fit,locked,predict
from train_planning_v2 import save
from train_recent_pooled_economic_rank import memory,dice,sampled_future
import train_graph_proposal_strata as fw

core=fw.ref.core
KEYS=fw.KEYS
SEED=50047000
BOARDS=66
QUOTA={"fit":14,"hold":12}
TAPES={"fit":8,"hold":8}
MARGIN=.04


def add(roads,e,p):
    return roads[:e]+(p,)+roads[e+1:]


@lru_cache(maxsize=2048)
def routes(buildings,roads,p):
    """Path witnesses of at most two *unbuilt* edges, in legal build order."""
    found={}
    def record(net,edge_set):
        for site in core.access(buildings,net,p):
            paths=found.setdefault(site,set())
            trial=frozenset(edge_set)
            if not any(w<=trial for w in paths):
                paths.difference_update([w for w in paths if trial<w])
                paths.add(trial)
    record(roads,())
    for e in available_road_sites(buildings,roads,p):
        one=add(roads,e,p)
        record(one,(e,))
        for f in available_road_sites(buildings,one,p):
            record(add(one,f,p),(e,f))
    return tuple((i,tuple(sorted((tuple(sorted(w)) for w in paths),key=lambda w:(len(w),w))))
                 for i,paths in sorted(found.items()))


def topology(v,node,excluded):
    robust,nominal=0.,0.
    certs=[]
    for site,paths in routes(node.buildings,node.roads,v.seat):
        if site in excluded:
            continue
        d=len(paths[0])
        common=set(paths[0]).intersection(*map(set,paths[1:]))
        resilient=not common
        if resilient:
            # Cost of the cheapest surviving witness in the worst single-edge failure.
            universe={e for path in paths for e in path}
            delay=max((min(len(w) for w in paths if blocked not in w) for blocked in universe),default=d)
        else:
            delay=None
        q=sum(6-abs(7-v.board.numbers[t]) for t in TOUCHES[site]
              if v.board.numbers[t] and t!=v.robber)
        nominal=max(nominal,q-2*d)
        if delay is not None:
            robust=max(robust,q-2*delay)
        certs.append([site,q,d,delay,sorted(common)])
    return nominal,robust,certs


def capture(bot,v,a,i):
    p=v.seat
    if (a.kind!="road" or v.offer is not None or v.phase!="main" or
        not 4<=v.scores[p]<=8 or a not in v.actions):
        return None
    qa=bot.score(v,a)
    if qa>=100 or certificate(v):
        return None
    root=core.initial(v)
    one=advance(root,p,v.board,a)
    if one.road_holder!=root.road_holder:
        return None
    excluded=set(core.access(root.buildings,root.roads,p))
    u,g,old=topology(v,one,excluded)
    rows=[]
    for qb,b in sorted(((bot.score(v,m),m) for m in v.actions if m.kind=="road" and m!=a),
                       key=lambda z:(-z[0],z[1].args))[:5]:
        if qb>=100 or qb<qa-8:
            continue
        two=advance(root,p,v.board,b)
        if two.road_holder!=root.road_holder:
            continue
        ub,gb,new=topology(v,two,excluded)
        # Demand route redundancy, not simply an immediate funded site.
        if gb>g and gb>=u and any(d>0 and delay is not None and q-2*delay==gb for _,q,d,delay,_ in new):
            rows.append((gb,ub,qb,b.args,b,new))
    if not rows:
        return None
    gb,ub,qb,_,b,new=max(rows,key=lambda z:z[:4])
    prefix=[v.turn/100,v.scores[p]/10,max(v.scores)/10,sum(v.hand)/12,(qb-qa)/8,
            u/15,(ub-u)/15,len(old)/10,(len(new)-len(old))/10]
    ext=[g/15,(gb-g)/15,((ub-gb)-(u-g))/15,
         (sum(r[3] is not None for r in new)-sum(r[3] is not None for r in old))/10]
    return dict(step=i,turn=v.turn,actions=[[m.kind,list(m.args)] for m in (a,b)],
                nominal=[u,ub],robust=[g,gb],sites=[old,new],x=prefix,extended=prefix+ext)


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
    return dict(base=fit(data),redundancy=fit(ext))


def metrics(data,heads):
    result={}
    for strict in (False,True):
        p=[r["position"] for r in data if r["strict"]==strict]
        base=[predict(heads["base"],x["x"]) for x in p]
        use={i for i,x in enumerate(p) if predict(heads["redundancy"],x["extended"])>=MARGIN}
        matched=set(sorted(range(len(p)),key=lambda i:(-base[i],i))[:len(use)])
        c=Counter()
        for i,x in enumerate(p):
            c["diff_matched"]+=int((i in use)!=(i in matched))
            pick=dict(anchor=False,always=True,base=base[i]>=MARGIN,redundancy=i in use,matched=i in matched)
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
                c["redundancy_"+("first" if j<len(x["rollouts"])//2 else "second")]+=y[int(pick["redundancy"])][0]-y[0][0]
        result[str(int(strict))]=dict(c)
    return result


def gate(m):
    return all(c["redundancy_edits"]>=4 and c["diff_matched"]>=2 and c["redundancy"]>=max(c[k] for k in ("anchor","always","base","matched"))+2
               and min(c["redundancy_first"],c["redundancy_second"])>=0 for c in m.values())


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
