"""Fit mature development-card opportunity cost from exact legal alternatives."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from simulator import Action, COSTS, longest_road
from train_project_menu_rank import min_deficit
from train_expert_disagreement import RIDGE, locked, predict
from train_planning_v2 import save
import train_paid_move_transfer as p

DEV=("knight","roads","plenty","monopoly")
PAID=("city","settlement","road","buy","bank")
DIRS=("play>funded","funded>play")
TAPES={"fit":4,"hold":8}
CAP={"fit":16,"hold":12}
MARGIN=.035


def menu(bot,v,a,step):
    if (v.phase!="main" or v.offer is not None or not 3<=v.scores[v.seat]<=8
        or max(v.scores)>=9 or a.kind not in DEV+PAID or a not in v.actions):
        return None
    types=PAID if a.kind in DEV else DEV
    matches=[b for b in v.actions if b.kind in types]
    if not matches:
        return None
    scores=[(bot.score(v,b),b) for b in v.actions if b.kind in DEV+PAID]
    if max(s for s,_ in scores)>=100:
        return None
    rank={b:s for s,b in scores}
    b=max(matches,key=lambda m:(rank[m],m.kind,m.args))
    play=a if a.kind in DEV else b
    funded=b if a.kind in DEV else a
    i=v.seat
    scores=[v.scores[j] for j in range(4) if j!=i]
    roads=[longest_road(v.buildings,v.roads,j) for j in range(4)]
    opp_knights=max(k for j,k in enumerate(v.knights_played) if j!=i)
    opp_road=max(k for j,k in enumerate(roads) if j!=i)
    mature=[(k,v.turn-age) for k,age in v.development if age<v.turn and k in DEV]
    ages=[age for k,age in mature if k==play.kind]
    if not ages:
        raise ValueError("Legal card not mature")
    basic=[v.turn/100,v.scores[i]/10,max(scores)/10,sum(v.hand)/12,(rank[b]-rank[a])/10,
           int(a==play),*(int(play.kind==k) for k in DEV),*(int(funded.kind==k) for k in PAID)]
    extra=[len(ages)/4,min(max(ages),30)/30,len({k for k,_ in mature if k!=play.kind})/3,
           max(0,max(3,opp_knights+1)-v.knights_played[i])/6,
           max(0,max(5,opp_road+1)-roads[i])/10,int(v.army_award==i),int(v.road_award==i),
           *(min_deficit(v.hand,COSTS[k])/5 for k in ("city","settlement","road","buy")),
           *(min(4,h)/4 for h in v.hand),
           *((np.asarray(play.args)/2).tolist() if play.kind=="plenty" else [0]*5),
           *(int(play.kind=="monopoly" and play.args==(j,)) for j in range(5)),
           v.development_remaining/25]
    return dict(key=DIRS[int(a!=play)],step=step,turn=v.turn,card=play.kind,
                actions=[p.core.packed(a),p.core.packed(b)],x=basic,extra=extra)


def census(args):
    seed,order,seat,strict=args
    sim=p.core.source(*args)
    menus={}
    for i in range(20000):
        if sim.game.winner is not None:
            return dict(seed=seed,order=order,seat=seat,strict=strict,menus=list(menus.values()))
        bot,v=sim.decision()
        before=locked(bot)
        a=bot.choose(v)
        if v.seat==seat and not before and not locked(bot):
            m=menu(bot,v,a,i)
            if m is not None:
                k=(m["key"],m["card"])
                menus.setdefault(k,m)
        sim.advance(a)
    raise ValueError("Nonterminal census game")


def schedule(data):
    plan,coverage={},{}
    for fold,rows in data.items():
        used=set()
        plan[fold],coverage[fold]=[],{}
        for d in DIRS:
            for strict in (False,True):
                q=[{**{k:r[k] for k in ("seed","order","seat","strict")},"position":m}
                   for r in rows if r["strict"]==strict for m in r["menus"] if m["key"]==d]
                coverage[fold][d+"/"+str(strict)]=dict(Counter(r["position"]["card"] for r in q))
                q=[r for r in q if (r["seed"],r["seat"],strict) not in used]
                boards,seats,orders,cards=Counter(),Counter(),Counter(),Counter()
                q.sort(key=lambda r:sha256(repr(r).encode()).digest())
                if len({r["seed"] for r in q})<CAP[fold]:
                    return coverage,{}
                for _ in range(CAP[fold]):
                    r=min(q,key=lambda x:(boards[x["seed"]],cards[x["position"]["card"]],
                                          seats[x["seat"]],orders[x["order"]]))
                    identity=(r["seed"],r["seat"],strict)
                    q=[x for x in q if (x["seed"],x["seat"],strict)!=identity]
                    used.add(identity)
                    plan[fold].append(r)
                    boards[r["seed"]]+=1
                    cards[r["position"]["card"]]+=1
                    seats[r["seat"]]+=1
                    orders[r["order"]]+=1
                if len(cards)<2:
                    return coverage,{}
    return coverage,plan


def label(job):
    r,n=job
    q=r["position"]
    sim=p.core.source(*(r[k] for k in ("seed","order","seat","strict")))
    for i in range(q["step"]+1):
        bot,v=sim.decision()
        before=locked(bot)
        a=bot.choose(v)
        if i!=q["step"]:
            sim.advance(a)
    if v.seat!=r["seat"] or before or locked(bot) or menu(bot,v,a,i)!=q:
        raise ValueError("Exact legal replay mismatch")
    k,args=q["actions"][1]
    b=Action(k,tuple(args))
    tapes=p.keys(r,n)
    return {**r,"position":{**q,"tapes":tapes,"outcomes":[
        [p.prior.branch(sim,m,t,r["seat"]) for m in (a,b)] for t in tapes]}}


def features(q,arm):
    return q["x"]+(q["extra"] if arm=="rich" else [])


def fit(rows):
    y=np.asarray([p.effect(r["position"]) for r in rows])
    out={}
    for k in ("base","rich"):
        x=np.asarray([features(r["position"],k) for r in rows])
        c=x.mean(axis=0)
        s=np.maximum(x.std(axis=0),.10)
        z=np.column_stack((np.ones(len(x)),(x-c)/s))
        reg=np.diag([RIDGE/4]+[RIDGE]*x.shape[1])
        w=np.linalg.solve(z.T@z/len(z)+reg,z.T@y/len(z))
        out[k]=dict(center=c.tolist(),scale=s.tolist(),weights=w.tolist())
    return out


def metrics(rows,models):
    out={}
    for strict in (False,True):
        wins,edits=Counter(),Counter()
        halves=[Counter(),Counter()]
        n=0
        card_tally={}
        for row in rows:
            if row["strict"]!=strict:
                continue
            q=row["position"]
            use={k:int(predict(models[k],features(q,k))>=MARGIN) for k in models}
            edits.update(use)
            edits["disagree"]+=use["base"]!=use["rich"]
            cells=card_tally.setdefault(q["card"],Counter())
            cells["menus"]+=1
            for i,tape in enumerate(q["outcomes"]):
                n+=1
                for k,j in (dict(anchor=0,always=1)|use).items():
                    win=tape[j][0]
                    wins[k]+=win
                    halves[i//4][k]+=win
                    cells[k]+=win
        out["strict" if strict else "ordinary"]=dict(n=n,wins=wins,edits=edits,halves=halves,by_card=card_tally)
    return out


def passes(r):
    return all(g["edits"]["rich"]>=6 and g["edits"]["disagree"]>=4
               and g["wins"]["rich"]>max(g["wins"][k] for k in ("anchor","base"))
               and all(h["rich"]>=h["anchor"] for h in g["halves"]) for g in r.values())


def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument("--output",required=True,type=Path)
    a.add_argument("--seed",type=int,default=37847000)
    a.add_argument("--boards",type=int,default=84)
    a.add_argument("--workers",type=int,default=7)
    a=a.parse_args()
    if not 0<a.boards<1000 or a.boards%6:
        raise ValueError("Require complete order blocks")
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_bytes())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (p.prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=p.prior.PIN:
        raise ValueError("Unexpected incumbent")
    meta=dict(seed=a.seed,boards=a.boards,champion_sha256=p.prior.PIN,graph_sha256=sha256(graph).hexdigest(),
              simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),tapes=TAPES,
              base=check_output(["git","rev-parse","HEAD"],text=True).strip())
    def raw(k,d):
        return p.core.write_raw(a.output.with_suffix("."+k+".json.gz"),d)
    with ProcessPoolExecutor(a.workers,initializer=p.prior.init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        data={}
        for f,off in (("fit",0),("hold",2000)):
            data[f]=list(pool.map(census,((a.seed+off+i,i%6,s,b) for i in range(a.boards)
                                           for b in (False,True) for s in range(4))))
            print("census",f,len(data[f]),flush=True)
        coverage,plan=schedule(data)
        report=dict(meta=meta,coverage=coverage,census_sha256=raw("census",data),
                    plan_sha256=raw("plan",plan),diagnostic_pass=False)
        print("plan frozen",{k:len(v) for k,v in plan.items()},coverage,flush=True)
        if plan:
            def collect(f):
                rows=[]
                for i,r in enumerate(pool.map(label,((r,TAPES[f]) for r in plan[f])),1):
                    rows.append(r)
                    if i%8==0:
                        print(f,i,flush=True)
                return rows
            fresh=collect("fit")
            model=fit(fresh)
            mp=a.output.with_suffix(".model.json")
            save(mp,model)
            report.update(model_sha256=sha256(mp.read_bytes()).hexdigest(),fit_sha256=raw("fit",fresh))
            print("model frozen",report["model_sha256"],flush=True)
            held=collect("hold")
            stats=metrics(held,model)
            report.update(hold_sha256=raw("hold",held),hold=stats,diagnostic_pass=passes(stats))
    save(a.output,report)
    print("done",report["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
