"""Test joint survival of a road's short port portfolio, not independent sites."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from subprocess import check_output

from collect_public_afterstate_menus import stable
from train_planning_v2 import ci,save
import check_counterfactual_port_routes as previous

P=previous.prior
B=P.B
SEED=39647000
BOARDS=216
CAP=60
TAPES=3
MIN_GAIN=1.0
FLOOR=24


def choices(arms,seat):
    out={"geometry":0,"joint":0}
    if seat==3:
        return out
    a=arms[0]
    ids=[0]+[i for i,b in enumerate(arms[1:],1) if
             b["nonport"]>=a["nonport"]-1 and b["pips"]>=a["pips"]-2]
    for mode in out:
        i=max(ids,key=lambda j:(arms[j][mode],-j))
        if arms[i][mode]>a[mode]+MIN_GAIN:
            out[mode]=i
    return out


def menu(s,rows):
    v=s.game.view()
    profile=P.board_features(v.board)
    own=next(i for i,b in enumerate(v.buildings) if b==(v.seat,1))
    launch=profile[own][0]
    ownports=set(profile[own][2])
    worlds=P.source.shadows(v)
    arms=[]
    for r in rows:
        e=r["edge"]
        targets=P.short(v.buildings,v.roads,v.seat,e)
        q={}
        for i,d in targets.items():
            types=set(profile[i][2])-ownports
            if types:
                supply=max((sum(launch)/5 if k is None else launch[k] for k in types))
                q[i]=4+(2-d)*1.0+.20*sum(profile[i][0])+.18*supply

        def portfolio(sites):
            scores=sorted((v for i,v in q.items() if i in sites),reverse=True)
            return scores[0]+(.2*scores[1] if len(scores)>1 else 0) if scores else 0

        forecasts=[portfolio(P.short(w,v.roads,v.seat,e)) for w in worlds]
        nonport=[i for i in targets if i not in q]
        arms.append(dict(edge=e,targets=sorted(q),nonport=len(nonport),
                         pips=max((sum(profile[i][0]) for i in targets),default=0),
                         geometry=portfolio(targets),joint=mean(forecasts),
                         votes=sum(f>0 for f in forecasts)))
    return arms,choices(arms,v.seat)


def census(args):
    seed,order,seat=args
    s,rows=B.opening((*args,False))
    arms,picks=menu(s,rows)
    return dict(seed=seed,order=order,seat=seat,arms=arms,picks=picks)


def select(rows):
    """Read only forecasts, balancing board, anchor-port stratum, seat and order."""
    pool=[r for r in rows if r["picks"]["geometry"]!=r["picks"]["joint"]]
    unique=len({r["seed"] for r in pool})
    if unique<FLOOR:
        return []
    out=[]
    bs,ss,os,ps=Counter(),Counter(),Counter(),Counter()
    def stratum(r):
        return bool(r["arms"][0]["targets"])
    while pool and len(out)<CAP:
        r=min(pool,key=lambda z:(bs[z["seed"]],ss[z["seat"]]+os[z["order"]]+ps[stratum(z)],
                                stable("joint-road-sample",z["seed"],z["seat"])))
        pool.remove(r)
        bs[r["seed"]]+=1
        ss[r["seat"]]+=1
        os[r["order"]]+=1
        ps[stratum(r)]+=1
        out.append(r)
    return out


def resolve(task):
    r,strict=task
    seed,order,seat=(r[k] for k in ("seed","order","seat"))
    sim,raw=B.opening((seed,order,seat,strict))
    v=sim.game.view()
    arms,picks=menu(sim,raw)
    if arms!=r["arms"] or picks!=r["picks"]:
        raise ValueError("Setup differs by trading regime")
    ids=sorted({0,*picks.values()})
    keys=[int(stable("port-portfolio",seed,seat,strict,t)[:15],16) for t in range(TAPES)]
    actual={}
    for i in ids:
        a=arms[i]
        reachable,_=previous.actual(sim,a["edge"],seat,v)
        actual[i]=any(q in reachable for q in a["targets"])
    memo=B.memory(sim)
    labels=[[B.branch(sim,memo,arms[i]["edge"],key,seat,arms[i]["targets"]) for i in ids] for key in keys]
    return dict(seed=seed,order=order,seat=seat,strict=strict,ids=ids,keys=keys,
                actual=[actual[i] for i in ids],labels=labels)


def summarize(data,picks):
    index={(r["seed"],r["seat"]):r for r in picks}
    out={}
    for strict in (False,True):
        stats={k:Counter() for k in ("incumbent","geometry","joint")}
        effects=defaultdict(list)
        for r in (z for z in data if z["strict"]==strict):
            options=index[r["seed"],r["seat"]]
            ids={k:r["ids"].index(i) for k,i in dict(incumbent=0,**options["picks"]).items()}
            for k,j in ids.items():
                stats[k].update(menus=1,reachable=int(r["actual"][j]),n=len(r["labels"]),
                                wins=sum(t[j][0] for t in r["labels"]),
                                paid_port=sum(t[j][1] is not None for t in r["labels"]))
            for t in r["labels"]:
                effects[r["seed"]].append([t[ids["joint"]][0]-t[ids[k]][0] for k in ("incumbent","geometry")])
        out["strict" if strict else "ordinary"]=dict(arms=stats,ci=[ci([
            mean(v[j] for v in vals) for vals in effects.values()]) for j in range(2)])
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    d=Path("docs")
    cat={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    champ,graph=[(d/cat[k]["path"]).read_bytes() for k in (B.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=B.PIN:
        raise ValueError("Incorrect incumbent")
    with ProcessPoolExecutor(a.workers,initializer=B.init,initargs=(str(d/"runtime"),json.loads(champ),graph)) as pool:
        rows=list(pool.map(census,((SEED+i,i%6,s) for i in range(BOARDS) for s in range(4)),chunksize=4))
        z=B.write_raw(a.output.with_suffix(".census.json.gz"),rows)
        picks=select(rows)
        support=Counter()
        for r in rows:
            i,j=r["picks"]["joint"],r["picks"]["geometry"]
            support.update(joint=int(i!=0),geometry=int(j!=0),disagreements=int(i!=j))
            if i!=j:
                support.update(with_original_port=int(bool(r["arms"][0]["targets"])),
                               consensus=int(all(r["arms"][k]["votes"] in (0,3) for k in (i,j))))
        report=dict(seed=SEED,boards=BOARDS,support=support,census_sha256=z,sample=len(picks),
                    base=check_output(["git","rev-parse","HEAD"],text=True).strip())
        print("setup support",support,"sample",len(picks),flush=True)
        if picks:
            data=[]
            for r in pool.map(resolve,((r,t) for r in picks for t in (False,True)),chunksize=1):
                data.append(r)
                if len(data)%24==0:
                    print("terminal menus",len(data),flush=True)
            report.update(terminal_sha256=B.write_raw(a.output.with_suffix(".terminal.json.gz"),data),
                          results=summarize(data,picks))
            print(report["results"],flush=True)
    save(a.output,report)


if __name__=="__main__":
    main()
