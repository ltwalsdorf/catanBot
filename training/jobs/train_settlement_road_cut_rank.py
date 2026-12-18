"""Rank same-cost settlement sites that can cut a rival road network."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from planning_certified_finish import certificate
from planning_v2 import production
from simulator import Action, Game, available_road_sites, bank_rate, longest_road
from board import INCIDENT
from train_expert_disagreement import locked
from train_planning_v2 import save
import train_mature_card_opportunity as learner

p,c=learner.p,learner.p.core
TAPES=learner.TAPES
CAP={"fit":24,"hold":16}
FLOOR=8


def cut_effect(v, placed, lengths, site):
    """Exact loss in trail length with no-op pruning at a path endpoint."""
    after=list(lengths)
    for j in range(4):
        if j!=v.seat and sum(v.roads[e]==j for e in INCIDENT[site])>=2:
            after[j]=longest_road(placed,v.roads,j)
    holder=v.road_award
    new=Game.award(after,5,holder)
    loss=[before-end for before,end in zip(lengths,after,strict=True)]
    removed=holder is not None and holder!=v.seat and new!=holder and loss[holder]>0
    threatened=[j for j in range(4) if j!=v.seat and loss[j]>=2
                and (holder==j or lengths[j]>=max(4,max(lengths)-1))]
    target=holder if removed else max(threatened,key=lambda j:(loss[j],v.scores[j],-j),default=None)
    return target, removed, new, loss


def menu(bot,v,a,i):
    own=v.scores[v.seat]
    if v.phase!="main" or v.offer is not None or own>=9 or a.kind!="settlement" or a not in v.actions:
        return None
    sites=[m for m in v.actions if m.kind=="settlement"]
    if len(sites)<2 or not any(
        any(sum(v.roads[e]==j for e in INCIDENT[m.args[0]])>=2 for j in range(4) if j!=v.seat)
        for m in sites):
        return None
    if certificate(v):
        return None
    lengths=[longest_road(v.buildings,v.roads,j) for j in range(4)]
    before=production(v.board,v.buildings,v.robber)[v.seat]
    peak=max(v.scores[j] for j in range(4) if j!=v.seat)
    options={}
    for m in sites:
        site=m.args[0]
        placed=list(v.buildings)
        placed[site]=(v.seat,1)
        placed=tuple(placed)
        target,removed,new,loss=cut_effect(v,placed,lengths,site)
        rate=production(v.board,placed,v.robber)[v.seat]
        local=[*(r-q for r,q in zip(rate,before,strict=True)),
               *(bank_rate(v.board.ports,placed,v.seat,j)/4 for j in range(5)),
               len(available_road_sites(placed,v.roads,v.seat))/15]
        score=bot.score(v,m)
        # An award transfer can reach ten even with own score initially eight.
        points=own+1+2*(int(new==v.seat)-int(v.road_award==v.seat))
        if score>=100 or points>=10:
            return None
        options[m]=(score,local,target,removed,new,loss)
    ua=options[a]
    candidates=[m for m in sites if (options[m][2] is None)!=(ua[2] is None)]
    if not candidates:
        return None
    b=max(candidates,key=lambda m:(options[m][0],m.args))
    ub=options[b]
    if ua[2] is None and max(ua[5]) or ub[2] is None and max(ub[5]):
        return None  # comparison site must leave all rival trail lengths unchanged
    anchor_cut=ua[2] is not None
    cut=ua if anchor_cut else ub
    target,removed,new,loss=cut[2:]
    sign=-1 if anchor_cut else 1
    base=[v.turn/100,own/10,peak/10,(ub[0]-ua[0])/10,
          *(y-x for x,y in zip(ua[1],ub[1],strict=True))]
    extra=[sign*int(removed),sign*loss[target]/5,sign*v.scores[target]/10,
           sign*lengths[target]/15,sign*int(v.road_award==target),
           sign*int(new==v.seat),sign*int(new is not None and new not in (v.seat,target)),
           sign*sum(loss)/10]
    return dict(step=i,turn=v.turn,key="award" if removed else "trail",
                actions=[c.packed(a),c.packed(b)],x=base,extra=extra,
                own_points=own,rival_points=peak,direction="cut>plain" if anchor_cut else "plain>cut",
                loss=loss,old_award=v.road_award,new_award=new,cut_seat=target)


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
            counts[fold][str(strict)]=dict(boards=n,menus=len(q),exact_award=sum(r["position"]["key"]=="award" for r in q),
                                           anchor_cut=sum(r["position"]["direction"]=="cut>plain" for r in q))
            q.sort(key=lambda r:sha256(repr(r).encode()).digest())
            boards,seats,orders,directions=Counter(),Counter(),Counter(),Counter()
            for _ in range(min(CAP[fold],n)):
                r=min(q,key=lambda r:(boards[r["seed"]],directions[r["position"]["direction"]],
                                      seats[r["seat"]],orders[r["order"]],r["position"]["key"]!="award"))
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
        raise ValueError("Exact settlement choice failed replay")
    k,args=q["actions"][1]
    b=Action(k,tuple(args))
    tapes=p.keys(r,TAPES[f])
    return {**r,"position":{**q,"tapes":tapes,"outcomes":[
        [p.prior.branch(sim,m,k,r["seat"]) for m in (a,b)] for k in tapes]}}


def metrics(rows,heads):
    compatible=[{**r,"position":{**r["position"],"card":r["position"]["key"]}} for r in rows]
    r=learner.metrics(compatible,heads)
    for mode,g in r.items():
        g["wins"]["always_cut"]=sum(
            tape[q["direction"]=="plain>cut"][0] for row in rows
            if row["strict"]==(mode=="strict") for q in [row["position"]] for tape in q["outcomes"])
    return {k:{**{a:b for a,b in v.items() if a!="by_card"},"by_cut":v["by_card"]} for k,v in r.items()}


def passes(stats):
    return learner.passes(stats) and all(v["wins"]["rich"]>=v["wins"]["always_cut"] for v in stats.values())


def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument("--output",required=True,type=Path)
    a.add_argument("--seed",type=int,default=38247000)
    a.add_argument("--boards",type=int,default=120)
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
