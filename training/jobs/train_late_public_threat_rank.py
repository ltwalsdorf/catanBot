"""Rank late legal economic moves without overriding certified wins."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from planning_certified_finish import certificate
from planning_v2 import production
from simulator import Action, bank_rate, longest_road
from train_expert_disagreement import locked
from train_planning_v2 import save
import train_mature_card_opportunity as learner

p,c=learner.p,learner.p.core
TAPES=learner.TAPES
CAP=learner.CAP
KINDS=c.KINDS


def menu(bot,v,a,i):
    own=v.scores[v.seat]
    rivals=[(v.seat+j)%4 for j in (1,2,3)]
    peak=max(v.scores[j] for j in rivals)
    if (v.phase!="main" or v.offer is not None or not 6<=own<=9 or not 7<=peak<=9
        or a.kind not in KINDS or a not in v.actions):
        return None
    pool=[m for m in v.actions if m.kind in KINDS and m.kind!=a.kind]
    if not pool:
        return None
    root=c.initial(v)
    s=c.signature(v,a,root)
    options=[(bot.score(v,m),m,c.signature(v,m,root)) for m in pool]
    if (s[0]>=10 or bot.score(v,a)>=100 or any(k>=100 or u[0]>=10 for k,_,u in options)
        or certificate(v)):
        return None
    candidates=[(k,m,u) for k,m,u in options if any(abs(x-y)>1e-7 for x,y in zip(s,u,strict=True))]
    if not candidates:
        return None
    k,b,u=max(candidates,key=lambda z:(z[1].kind!="end",z[0],z[1].kind,z[1].args))
    delta=[y-x for x,y in zip(s,u,strict=True)]
    head=[v.turn/100,own/10,peak/10,sum(v.hand)/12,v.development_remaining/25,
          *delta,*(int(b.kind==j)-int(a.kind==j) for j in KINDS),(k-bot.score(v,a))/10]
    rates=production(v.board,v.buildings,v.robber)
    longest=[longest_road(v.buildings,v.roads,j) for j in range(4)]
    route_target=max(5,1+max(longest))
    army_target=max(3,1+max(v.knights_played))
    threat=[]
    for j in rivals:
        cities=sum(b==(j,2) for b in v.buildings)
        sites=sum(b==(j,1) for b in v.buildings)
        size=v.hand_sizes[j]
        threat.extend([v.scores[j]/10,size/12,sum(rates[j]),v.development_sizes[j]/5,
                       int(sites>0 and cities<4 and size>=5),
                       int(v.development_remaining>0 and size>=3),
                       max(0,route_target-longest[j])/10,max(0,army_target-v.knights_played[j])/5,
                       sum(bank_rate(v.board.ports,v.buildings,j,r)<4 for r in range(5))/5])
    tight=int(peak==9)
    threat.extend([tight*delta[0],tight*delta[1],tight*delta[3],tight*(int(b.kind=="end")-int(a.kind=="end"))])
    return dict(step=i,turn=v.turn,key="rival9" if tight else "rival7-8",
                actions=[c.packed(a),c.packed(b)],x=head,extra=threat,
                own_points=own,rival_points=peak,direction=a.kind+">"+b.kind)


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
        used=set()
        for key in ("rival9","rival7-8"):
            for strict in (False,True):
                q=[{**{k:r[k] for k in ("seed","seat","order","strict")},"position":m}
                   for r in rows if r["strict"]==strict for m in r["menus"] if m["key"]==key]
                counts[fold][key+"/"+str(strict)]=len({r["seed"] for r in q})
                q=[r for r in q if (r["seed"],r["seat"],strict) not in used]
                q.sort(key=lambda r:sha256(repr(r).encode()).digest())
                if len({r["seed"] for r in q})<CAP[fold]:
                    return counts,{}
                boards,seats,orders,directions=Counter(),Counter(),Counter(),Counter()
                for _ in range(CAP[fold]):
                    r=min(q,key=lambda r:(boards[r["seed"]],directions[r["position"]["direction"]],
                                          seats[r["seat"]],orders[r["order"]]))
                    key0=(r["seed"],r["seat"],strict)
                    q=[a for a in q if (a["seed"],a["seat"],strict)!=key0]
                    used.add(key0)
                    boards[r["seed"]]+=1
                    seats[r["seat"]]+=1
                    orders[r["order"]]+=1
                    directions[r["position"]["direction"]]+=1
                    plan[fold].append(r)
                if len(directions)<2:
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
        raise ValueError("Exact late legal choice failed replay")
    k,args=q["actions"][1]
    b=Action(k,tuple(args))
    tapes=p.keys(r,TAPES[f])
    return {**r,"position":{**q,"tapes":tapes,"outcomes":[
        [p.prior.branch(sim,m,k,r["seat"]) for m in (a,b)] for k in tapes]}}


def metrics(rows,heads):
    compatible=[{**r,"position":{**r["position"],"card":r["position"]["key"]}} for r in rows]
    r=learner.metrics(compatible,heads)
    return {k:{**{a:b for a,b in v.items() if a!="by_card"},"by_threat":v["by_card"]} for k,v in r.items()}


def passes(stats):
    return learner.passes(stats) and all(all(g["rich"]>=g["anchor"] for g in v["by_threat"].values())
                                        for v in stats.values())


def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument("--output",required=True,type=Path)
    a.add_argument("--seed",type=int,default=38147000)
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
