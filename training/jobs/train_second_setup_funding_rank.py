"""Rank second setup roads by which new sites the starting hand can fund."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from simulator import Action, COSTS, covers
from board import EDGES, INCIDENT, road_expansion_sites
from planning_certified_finish import initial
from planning_snake import board_features
from train_project_menu_rank import rates
from weighted_bot import build_deficit
from train_expert_disagreement import locked
from train_planning_v2 import save
import train_mature_card_opportunity as learner

p,c=learner.p,learner.p.core
TAPES=learner.TAPES
CAP={"fit":32,"hold":24}
FLOOR=16
def requirement(roads):
    return tuple(x+roads*y for x,y in zip(COSTS["settlement"],COSTS["road"],strict=True))


def funding(v,claims,d):
    """One-roll frozen-board funding proxy; no trade, spending or future placements."""
    target=requirement(d)
    paid=tuple(d*x for x in COSTS["road"])
    hand=v.hand
    after=[(w,tuple(x+y for x,y in zip(hand,g,strict=True))) for w,g,_ in claims]
    return (sum(w for w,h in after if covers(h,paid))/36,
            sum(w for w,h in after if covers(h,target))/36,
            build_deficit(hand,target))


def profile(v,a,claims):
    prof=board_features(v.board)
    far=[]
    for i,d in road_expansion_sites(v.buildings,v.roads,v.seat,a.args[0]):
        if d not in (1,2):
            continue
        p,_,ports=prof[i]
        opponents={v.roads[e] for e in INCIDENT[i] if v.roads[e] not in (None,v.seat)}
        pips=sum(p)
        geom=(pips+(2 if ports else 0)-2*bool(opponents))/(10*d)
        road,settle,debt=funding(v,claims,d)
        score=geom*(.25 + .35*road + .65*settle)/(1+.22*debt)
        far.append((i,d,pips,int(bool(ports)),int(bool(opponents)),geom,road,settle,debt,score))
    if not far:
        return ([0.]*6,[0.]*6,0.,0)
    best=max(far,key=lambda q:(q[5],-q[0]))
    funded=max(far,key=lambda q:(q[9],-q[0]))
    _,d,p,port,contested,g,_,_,_,_=best
    _,fd,fp,fport,fc,fg,road,settle,debt,score=funded
    return ([len(far)/6,d/2,p/12,port,contested,g],
            [fd/2,road,settle,debt/8,score,fport],score,len(far))


def menu(bot,v,a,i):
    if (v.phase!="setup_road" or v.buildings.count((v.seat,1))!=2
        or v.roads.count(v.seat)!=1 or a.kind!="road" or a not in v.actions or len(v.actions)<2):
        return None
    old=[e for e,p in enumerate(v.roads) if p==v.seat][0]
    own={j for j,x in enumerate(v.buildings) if x==(v.seat,1)}
    anchor=next(iter(own-set(EDGES[old])),None)
    if anchor is None or any(anchor not in EDGES[m.args[0]] for m in v.actions):
        return None
    claims=tuple(rates(v,initial(v)))
    profiles={m:profile(v,m,claims) for m in v.actions}
    b=max((m for m in v.actions if m!=a),
          key=lambda m:(profiles[m][2],profiles[m][0][-1],bot.score(v,m),-m.args[0]))
    ga,fa,sa,na=profiles[a]
    gb,fb,sb,nb=profiles[b]
    if max(na,nb)==0:
        return None
    direction="alternative-funds" if sb>sa+1.e-8 else "incumbent-funds" if sa>sb+1.e-8 else "tied"
    missing=8-sum(x is not None for x in v.buildings)
    basic=[missing/3,(bot.score(v,b)-bot.score(v,a))/10,*(y-x for x,y in zip(ga,gb,strict=True))]
    extra=[*(h/4 for h in v.hand),*(y-x for x,y in zip(fa,fb,strict=True))]
    return dict(step=i,turn=v.turn,key="draft-open" if missing else "draft-complete",
                actions=[c.packed(a),c.packed(b)],x=basic,extra=extra,
                direction=direction,sites=sorted(own),anchor=anchor,left=missing,hand=list(v.hand),
                reach=[na,nb],funding_score=[sa,sb])


def census(args):
    seed,order,seat,strict=args
    s=c.source(*args)
    rows={}
    for i in range(16):
        bot,v=s.decision()
        was=locked(bot)
        a=bot.choose(v)
        if v.seat==seat and not was and not locked(bot):
            q=menu(bot,v,a,i)
            if q is not None:
                rows.setdefault((q["key"],q["direction"]),q)
        s.advance(a)
    return dict(seed=seed,order=order,seat=seat,strict=strict,menus=list(rows.values()))


def schedule(census):
    plan,counts={},{}
    for fold,rows in census.items():
        plan[fold],counts[fold]=[],{}
        for strict in (False,True):
            q=[{**{k:r[k] for k in ("seed","seat","order","strict")},"position":m}
               for r in rows if r["strict"]==strict for m in r["menus"]]
            n=len({r["seed"] for r in q})
            counts[fold][str(strict)]=dict(boards=n,menus=len(q),full_draft=sum(r["position"]["key"]=="draft-complete" for r in q),
                                           better_funded_alternate=sum(r["position"]["direction"]=="alternative-funds" for r in q))
            q.sort(key=lambda r:sha256(repr(r).encode()).digest())
            boards,seats,orders,directions=Counter(),Counter(),Counter(),Counter()
            for _ in range(min(CAP[fold],n)):
                r=min(q,key=lambda r:(boards[r["seed"]],directions[r["position"]["direction"]],
                                      seats[r["seat"]],orders[r["order"]],r["position"]["key"]!="draft-complete"))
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
        raise ValueError("Exact second setup road failed replay")
    k,args=q["actions"][1]
    b=Action(k,tuple(args))
    tapes=p.keys(r,TAPES[f])
    return {**r,"position":{**q,"tapes":tapes,"outcomes":[
        [p.prior.branch(sim,m,k,r["seat"]) for m in (a,b)] for k in tapes]}}


def metrics(rows,heads):
    compatible=[{**r,"position":{**r["position"],"card":r["position"]["key"]}} for r in rows]
    r=learner.metrics(compatible,heads)
    for mode,g in r.items():
        g["wins"]["funding_only"]=sum(
            tape[q["direction"]=="alternative-funds"][0] for row in rows
            if row["strict"]==(mode=="strict") for q in [row["position"]] for tape in q["outcomes"])
    return {k:{**{a:b for a,b in v.items() if a!="by_card"},"by_draft":v["by_card"]} for k,v in r.items()}


def passes(stats):
    return learner.passes(stats) and all(v["wins"]["rich"]>=v["wins"]["funding_only"] for v in stats.values())


def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument("--output",required=True,type=Path)
    a.add_argument("--seed",type=int,default=38447000)
    a.add_argument("--boards",type=int,default=72)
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
