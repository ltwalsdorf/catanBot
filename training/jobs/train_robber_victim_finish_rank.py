"""Rank legal victims on the same robber tile using public hand estimates."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from simulator import Action, COSTS, available_road_sites, covers
from planning_economy_beam import access
from weighted_bot import build_deficit, position_build_objectives
from train_expert_disagreement import locked
from train_planning_v2 import save
import train_mature_card_opportunity as learner

p,c=learner.p,learner.p.core
TAPES=learner.TAPES
CAP={"fit":32,"hold":24}
FLOOR=16
RECIPES=("city","settlement","buy","road")


def feasible(v,seat):
    kinds=dict(position_build_objectives(v.buildings,v.roads,seat))
    if not access(v.buildings,v.roads,seat):
        kinds.pop("settlement",None)
    if not available_road_sites(v.buildings,v.roads,seat):
        kinds.pop("road",None)
    if not v.development_remaining:
        kinds.pop("buy",None)
    return kinds


def estimate(v,seat,distribution):
    """Compute expected one-card effects from the focal bot's public posterior."""
    samples=sorted(((tuple(h),w) for h,w in distribution.items()
                    if w>0 and sum(h)==v.hand_sizes[seat] and sum(h)),
                   key=lambda z:(-z[1],z[0]))[:16]
    included=sum(w for _,w in samples)
    if included<.40:
        return None
    theirs,ours=feasible(v,seat),feasible(v,v.seat)
    ready_loss=[0.]*len(RECIPES)
    focal_ready=[0.]*len(RECIPES)
    close_loss=close_gain=0.
    for h,w in samples:
        for r,count in enumerate(h):
            if not count:
                continue
            pr=w*count/sum(h)/included
            have=tuple(x-int(r==i) for i,x in enumerate(h))
            get=tuple(x+int(r==i) for i,x in enumerate(v.hand))
            for j,k in enumerate(RECIPES):
                cost=COSTS[k]
                if k in theirs:
                    ready_loss[j]+=pr*(covers(h,cost) and not covers(have,cost))
                    close_loss+=pr*(build_deficit(have,cost)>build_deficit(h,cost))/(1+build_deficit(h,cost))
                if k in ours:
                    focal_ready[j]+=pr*(not covers(v.hand,cost) and covers(get,cost))
                    close_gain+=pr*(build_deficit(get,cost)<build_deficit(v.hand,cost))/(1+build_deficit(get,cost))
    return [*ready_loss,*focal_ready,close_loss/4,close_gain/4,included]


def menu(bot,v,a,i):
    own=v.scores[v.seat]
    if v.phase!="robber" or own>=9 or a.kind!="robber" or a not in v.actions:
        return None
    tile,victim=a.args
    if victim is None:
        return None
    rivals=[j for j in range(4) if j!=v.seat]
    peak=max(v.scores[j] for j in rivals)
    if not 8<=peak<=9:
        return None
    legal=[m for m in v.actions if m.kind=="robber" and m.args[0]==tile and m.args[1] is not None and m!=a]
    if not legal:
        return None
    b=max(legal,key=lambda m:(v.scores[m.args[1]],bot.score(v,m),-m.args[1]))
    alternate=b.args[1]
    if max(v.scores[victim],v.scores[alternate])!=peak:
        return None
    va,vb=estimate(v,victim,bot.beliefs(victim)),estimate(v,alternate,bot.beliefs(alternate))
    if va is None or vb is None:
        return None
    scores=[v.scores[j] for j in (victim,alternate)]
    dist=[(j-v.seat)%4 for j in (victim,alternate)]
    sizes=[v.hand_sizes[j] for j in (victim,alternate)]
    direction="leader>other" if scores[0]>scores[1] else "other>leader" if scores[1]>scores[0] else "tied"
    basic=[v.turn/100,own/10,peak/10,scores[0]/10,scores[1]/10,dist[0]/3,dist[1]/3,
           sizes[0]/12,sizes[1]/12,(bot.score(v,b)-bot.score(v,a))/10]
    extra=[y-x for x,y in zip(va,vb,strict=True)]
    return dict(step=i,turn=v.turn,key="rival9" if peak==9 else "rival8",
                actions=[c.packed(a),c.packed(b)],x=basic,extra=extra,
                own_points=own,rival_points=peak,direction=direction,victim_scores=scores,
                hand_sizes=sizes,posterior_mass=[va[-1],vb[-1]])


def census(args):
    seed,order,seat,strict=args
    s=c.source(*args)
    rows={}
    for i in range(20000):
        if s.game.winner is not None:
            return dict(seed=seed,order=order,seat=seat,strict=strict,menus=list(rows.values()))
        bot,v=s.decision()
        was=locked(bot)
        a=bot.choose(v)
        if v.seat==seat and not was and not locked(bot):
            q=menu(bot,v,a,i)
            if q is not None:
                rows.setdefault((q["key"],q["direction"]),q)
        s.advance(a)
    raise ValueError("Unfinished exact source")


def schedule(census):
    plan,counts={},{}
    for fold,rows in census.items():
        plan[fold],counts[fold]=[],{}
        for strict in (False,True):
            q=[{**{k:r[k] for k in ("seed","seat","order","strict")},"position":m}
               for r in rows if r["strict"]==strict for m in r["menus"]]
            n=len({r["seed"] for r in q})
            counts[fold][str(strict)]=dict(boards=n,menus=len(q),rival9=sum(r["position"]["key"]=="rival9" for r in q),
                                           alternate_leader=sum(r["position"]["direction"]=="other>leader" for r in q))
            q.sort(key=lambda r:sha256(repr(r).encode()).digest())
            boards,seats,orders,directions=Counter(),Counter(),Counter(),Counter()
            for _ in range(min(CAP[fold],n)):
                r=min(q,key=lambda r:(boards[r["seed"]],directions[r["position"]["direction"]],
                                      seats[r["seat"]],orders[r["order"]],r["position"]["key"]!="rival9"))
                q=[a for a in q if a["seed"]!=r["seed"]]
                boards[r["seed"]]+=1
                seats[r["seat"]]+=1
                orders[r["order"]]+=1
                directions[r["position"]["direction"]]+=1
                plan[fold].append(r)
    if any(n["boards"]<FLOOR for g in counts.values() for n in g.values()):
        return counts,{}
    return counts,plan


def label(job):
    f,r=job
    q=r["position"]
    sim=c.source(*(r[k] for k in ("seed","order","seat","strict")))
    for i in range(q["step"]+1):
        bot,v=sim.decision()
        was=locked(bot)
        a=bot.choose(v)
        if i!=q["step"]:
            sim.advance(a)
    if v.seat!=r["seat"] or was or locked(bot) or menu(bot,v,a,i)!=q:
        raise ValueError("Exact robber victim choice failed replay")
    k,args=q["actions"][1]
    b=Action(k,tuple(args))
    tapes=p.keys(r,TAPES[f])
    return {**r,"position":{**q,"tapes":tapes,"outcomes":[
        [p.prior.branch(sim,m,k,r["seat"]) for m in (a,b)] for k in tapes]}}


def metrics(rows,heads):
    compatible=[{**r,"position":{**r["position"],"card":r["position"]["key"]}} for r in rows]
    r=learner.metrics(compatible,heads)
    for mode,g in r.items():
        g["wins"]["highest_score"]=sum(
            tape[q["direction"]=="other>leader"][0] for row in rows
            if row["strict"]==(mode=="strict") for q in [row["position"]] for tape in q["outcomes"])
    return {k:{**{a:b for a,b in v.items() if a!="by_card"},"by_threat":v["by_card"]} for k,v in r.items()}


def passes(stats):
    return learner.passes(stats) and all(v["wins"]["rich"]>=v["wins"]["highest_score"] for v in stats.values())


def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument("--output",required=True,type=Path)
    a.add_argument("--seed",type=int,default=38347000)
    a.add_argument("--boards",type=int,default=84)
    a.add_argument("--workers",type=int,default=7)
    a=a.parse_args()
    if not 0<a.boards<1000 or a.boards%6:
        raise ValueError("Require complete order blocks")
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_bytes())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (p.prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=p.prior.PIN:
        raise ValueError("Incorrect incumbent")
    meta=dict(seed=a.seed,boards=a.boards,tapes=TAPES,champion_sha256=p.prior.PIN,
              graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
              learner_sha256=sha256(Path(learner.__file__).read_bytes()).hexdigest(),
              base=check_output(["git","rev-parse","HEAD"],text=True).strip())
    def raw(k,data):
        return c.write_raw(a.output.with_suffix("."+k+".json.gz"),data)
    with ProcessPoolExecutor(a.workers,initializer=p.prior.init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        data={}
        for f,off in (("fit",0),("hold",2000)):
            data[f]=list(pool.map(census,((a.seed+off+i,i%6,s,b) for i in range(a.boards)
                                           for s in range(4) for b in (False,True))))
            print("census",f,len(data[f]),flush=True)
        coverage,plan=schedule(data)
        r=dict(meta=meta,coverage=coverage,census_sha256=raw("census",data),
               plan_sha256=raw("plan",plan),diagnostic_pass=False)
        print("plan frozen",{k:len(v) for k,v in plan.items()},coverage,flush=True)
        if plan:
            def collect(k):
                out=[]
                for i,row in enumerate(pool.map(label,((k,row) for row in plan[k])),1):
                    out.append(row)
                    if i%8==0:
                        print(k,i,flush=True)
                return out
            fresh=collect("fit")
            head=learner.fit(fresh)
            m=a.output.with_suffix(".model.json")
            save(m,head)
            r.update(fit_sha256=raw("fit",fresh),model_sha256=sha256(m.read_bytes()).hexdigest())
            print("model frozen",r["model_sha256"],flush=True)
            held=collect("hold")
            scores=metrics(held,head)
            r.update(hold_sha256=raw("hold",held),hold=scores,diagnostic_pass=passes(scores))
    save(a.output,r)
    print("done",r["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
