"""Fit Road Building play-versus-reserve timing on real public path options."""
import argparse
from collections import Counter
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

from simulator import Action,COSTS,longest_road,available_road_sites
from board import TOUCHES, EDGES, NEIGHBORS
from train_expert_disagreement import fit,locked,predict
from train_planning_v2 import save
from train_recent_pooled_economic_rank import memory,dice,sampled_future
import train_graph_proposal_strata as fw

core=fw.ref.core
KEYS=fw.KEYS
SEED=49647000
BOARDS=72
QUOTA={"fit":14,"hold":12}
TAPES={"fit":8,"hold":8}
MARGIN=.04


ROADS=Action("roads")
END=Action("end")


def pips(v,site):
    return sum(6-abs(7-v.board.numbers[t]) for t in TOUCHES[site]
               if v.board.numbers[t] and t!=v.robber)


def rival_fragility(v,edges,sites):
    actors=[j for j in range(4) if j!=v.seat]
    rival_sites={site for j in actors for site in core.access(v.buildings,v.roads,j)}
    rival_edges={e for j in actors for e in available_road_sites(v.buildings,v.roads,j)}
    # Rival reach is public topology only, never rival affordability.
    # A placeable adjacent settlement blocks a target by the distance rule.
    endangered={site for site in sites if site in rival_sites or any(q in rival_sites for q in NEIGHBORS[site])}
    interrupted=sum(any(q in rival_sites for q in EDGES[e]) for e in edges if e not in rival_edges)
    return (len(endangered),sum(e in rival_edges for e in edges),interrupted,
            max((pips(v,site) for site in endangered),default=0))


def capture(s,bot,v,a,i):
    if (a not in (ROADS,END) or v.phase!="main" or v.offer is not None
            or ROADS not in v.actions or END not in v.actions or not 3<=v.scores[v.seat]<=8
            or max(v.scores)>=9 or bot.score(v,a)>=100):
        return None
    j=v.seat
    roots=set(core.access(v.buildings,v.roads,j))
    fork=deepcopy(s,memory(s))
    fork.advance(ROADS)
    edges=[]
    for _ in range(2):
        if fork.game.phase!="free_road" or fork.game.winner is not None:
            break
        b,w=fork.decision()
        m=b.choose(w)
        if w.seat!=j or m.kind not in ("road","skip") or m not in w.actions:
            raise ValueError("Illegal free-road preview")
        if m.kind=="road":
            edges.append(m.args[0])
        fork.advance(m)
    g=fork.game
    if not edges or g.winner is not None or g.road_award!=v.road_award or g.phase!="main":
        return None
    after=tuple(g.roads)
    opened=set(core.access(v.buildings,after,j))-roots
    if not opened:
        return None
    leader=max(v.scores[k] for k in range(4) if k!=j)
    deficit=core.min_deficit(v.hand,COSTS["settlement"])
    x=[float(a==ROADS),v.scores[j]/10,leader/10,v.turn/100,deficit/4,len(roots)/5,
       len(opened)/4,max(map(lambda site:pips(v,site),opened))/15,
       longest_road(v.buildings,v.roads,j)/8,longest_road(v.buildings,after,j)/8]
    threat=rival_fragility(v,edges,opened)
    b=END if a==ROADS else ROADS
    return dict(step=i,turn=v.turn,actions=[[a.kind,[]],[b.kind,[]]],preview=edges,
                sites=sorted(opened),threat=list(threat),x=x,
                extended=x+[threat[0]/4,threat[1]/2,threat[2]/2,threat[3]/15])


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
            p=capture(s,bot,v,a,i)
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
    g.dice=dice(key^0xA46758)
    sampled_future(g,key^0xA46738)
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
    if v.seat!=r["seat"] or before or locked(bot) or capture(s,bot,v,a,i)!=p:
        raise ValueError("Wrong natural prefix")
    opts=[Action(k,tuple(z)) for k,z in p["actions"]]
    k=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(k*16,k*16+n))
    outcomes=[[branch(s,m,x,r["seat"]) for m in opts] for x in tapes]
    return dict(r,position=dict(p,tapes=tapes,rollouts=outcomes))


def fit_heads(data):
    ext=[{"position":dict(r["position"],x=r["position"]["extended"])} for r in data]
    return dict(base=fit(data),fragility=fit(ext))


def metrics(data,heads):
    result={}
    for strict in (False,True):
        p=[r["position"] for r in data if r["strict"]==strict]
        base=[predict(heads["base"],x["x"]) for x in p]
        use={i for i,x in enumerate(p) if predict(heads["fragility"],x["extended"])>=MARGIN}
        matched=set(sorted(range(len(p)),key=lambda i:(-base[i],i))[:len(use)])
        c=Counter()
        for i,x in enumerate(p):
            c["diff_matched"]+=int((i in use)!=(i in matched))
            pick=dict(anchor=False,always=True,base=base[i]>=MARGIN,fragility=i in use,matched=i in matched)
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
                c["fragility_"+("first" if j<len(x["rollouts"])//2 else "second")]+=y[int(pick["fragility"])][0]-y[0][0]
        result[str(int(strict))]=dict(c)
    return result


def gate(m):
    return all(c["fragility_edits"]>=4 and c["diff_matched"]>=2 and c["fragility"]>=max(c[k] for k in ("anchor","always","base","matched"))+2
               and min(c["fragility_first"],c["fragility_second"])>=0 for c in m.values())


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
