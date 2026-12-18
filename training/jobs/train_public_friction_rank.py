"""Rank economic actions from public trading friction, with permuted-history and no-history controls."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from collect_future_world_teacher import sampled_future
from collect_search_teacher import init
from diagnose_dice_variance import dice
from fit_dense_value import CONTROL,PIN
from train_discard_horizon import Conservative
from simulator import Action
import train_coverage_first_rank as core
from train_distinct_turn_plans import memory
from train_expert_disagreement import fit,locked,predict
from train_planning_v2 import save

TAILS=("ordinary","strict")
KINDS=core.KINDS
CAP={"fit":16,"hold":12}
FLOOR={"fit":12,"hold":8}
TAPES=4
MARGIN=.035


def friction(events,p):
    """Public decisions by rivals, with actual responder IDs after broadcasts."""
    turn=active=0
    offer=None
    raw=[]
    for e in events:
        if e.viewers is not None:
            continue
        k=e.kind
        if k=="turn":
            turn+=1
            active=e.data[0]
            offer=None
        elif k=="offer":
            offer=e.data[0]
        elif k in ("counter","accept","reject") and offer is not None:
            seat=e.data[0].maker if k=="counter" else e.data[0]
            if seat!=p:
                # At reply time the responder pays take and receives give.
                raw.append((turn,int(sum(offer.take)>sum(offer.give)),int(k=="accept")))
            if k=="counter":
                offer=e.data[0]
        elif k in ("trade","cancel") and offer is not None:
            seat=active if k=="trade" else e.data[0]
            if seat!=p:
                final=e.data[0] if k=="trade" else offer
                outgoing,incoming=(final.give,final.take) if final.maker==seat else (final.take,final.give)
                raw.append((turn,int(sum(outgoing)>sum(incoming)),int(k=="trade")))
            offer=None
    out=[0,0,0,0]
    for i,net,yes in raw:
        if turn-i<=24:
            out[2*net]+=1
            out[2*net+1]+=yes
    return out


def capture(sim,bot,v,a,menus,i):
    got=core.capture(bot,v,a,menus,i)
    if got:
        h=friction(sim.game.events,v.seat)
        for r in got.values():
            r["history"]=h
    return got


def census_job(job):
    seed,order,seat,strict=job
    sim=core.source(*job)
    menus={}
    for i in range(20000):
        if sim.game.winner is not None:
            return dict(seed=seed,order=order,seat=seat,strict=strict,menus=menus)
        b,v=sim.decision()
        prior=locked(b)
        a=b.choose(v)
        if v.seat==seat and not prior and not locked(b):
            menus.update(capture(sim,b,v,a,menus,i))
        sim.advance(a)
    raise ValueError("Unfinished source")


def schedule(census):
    groups={f:core.rows_by_direction(rows) for f,rows in census.items()}
    counts={f:core.count(g) for f,g in groups.items()}
    fit_g=groups["fit"]
    chosen=sorted((d for d,g in fit_g.items() if all(len(g.get(b,()))>=FLOOR["fit"] for b in (False,True))),
                  key=lambda d:(-min(len(fit_g[d][b]) for b in (False,True)),d))[:2]
    report=dict(counts=counts,directions=chosen)
    pools={}
    for f,g in groups.items():
        used=set(); picks=[]
        for d in chosen:
            for strict in (False,True):
                rows=sorted(g.get(d,{}).get(strict,[]),key=lambda r:sha256(
                    f"{d}/{r['seed']}/{r['seat']}/{strict}".encode()).digest())
                seats=set()
                board_load=Counter()
                seat_load=Counter()
                while rows:
                    r=min(rows,key=lambda z:(board_load[z["seed"]],seat_load[z["seat"]]))
                    rows.remove(r)
                    ident=(r["seed"],r["seat"],r["strict"])
                    if ident in used: continue
                    seats.add(ident)
                    used.add(ident)
                    board_load[r["seed"]]+=1
                    seat_load[r["seat"]]+=1
                    picks.append(r)
                    if len(seats)>=CAP[f]: break
                if len(seats)<FLOOR[f] or len({x[0] for x in seats})<FLOOR[f]//2:
                    return report,{}
        pools[f]=picks
    return report,pools if chosen else {}


class FixedProposal:
    def __init__(self,action):
        self.action=action

    def choose(self,v):
        return self.action


def install_ordinary(s,seat,prefix):
    for i,b in enumerate(s.bots):
        if i==seat:
            if isinstance(b,Conservative):
                raise ValueError("Focal bot unexpectedly wrapped")
        elif isinstance(b,Conservative)!=prefix:
            raise ValueError("Incorrect source regime")
        elif prefix:
            s.bots[i]=b.bot
    s.observers=[(i,b.observe) for i,b in enumerate(s.bots) if hasattr(b,"observe")]
    s.observer_seats=tuple(i for i,_ in s.observers)


def branch(sim,a,tape,seat,tail,prefix):
    s=deepcopy(sim,memory(sim))
    install_ordinary(s,seat,prefix)
    s.game.dice=dice(tape ^ 0x326D59)
    sampled_future(s.game,tape ^ 0x326D3A)
    s.game.validate(a)
    s.advance(a)
    veto=0
    for _ in range(20000):
        if s.game.winner is not None:
            return [int(s.game.winner==seat),s.game.turn,veto]
        b,v=s.decision()
        q=b.choose(v)
        if v.seat!=seat and tail=="strict" and q.kind in ("counter","accept","confirm"):
            z=Conservative(FixedProposal(q)).choose(v)
            veto+=z!=q
            q=z
        s.advance(q)
    raise ValueError("Unfinished continuation")


def label(r):
    sim=core.source(*(r[k] for k in ("seed","order","seat","strict")))
    p=r["position"]
    for i in range(p["step"]+1):
        bot,v=sim.decision()
        prior=locked(bot)
        a=bot.choose(v)
        if i<p["step"]:
            sim.advance(a)
    q=capture(sim,bot,v,a,{},i)
    if v.seat!=r["seat"] or prior or locked(bot) or p!=q.get(r["direction"]):
        raise ValueError("Exact incumbent prefix did not replay")
    k,args=p["actions"][1]
    b=Action(k,tuple(args))
    ti=(((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i)*16
    keys=list(range(ti,ti+TAPES))
    y={k:[[branch(sim,j,t,r["seat"],k,r["strict"]) for j in (a,b)] for t in keys] for k in TAILS}
    return {**r,"position":{**p,"tapes":keys,"tails":y}}


NAMES=("base","history","permuted")


def permute(rows):
    groups=defaultdict(list)
    out=[None]*len(rows)
    for i,r in enumerate(rows):
        groups[r["direction"]].append(i)
    for ids in groups.values():
        ids.sort(key=lambda i:sha256(str(tuple(rows[i][k] for k in ("seed","seat","strict","direction"))).encode()).digest())
        for i,j in zip(ids,ids[1:]+ids[:1],strict=True):
            out[i]=rows[j]["position"]["history"]
    return out


def vector(r,h=None):
    q=r["position"]["x"]
    if h is None:
        return q
    na,ya,nb,yb=h
    spread=[min(na,16)/16,min(nb,16)/16,(ya+1)/(na+3),(yb+1)/(nb+3)]
    road=float(r["direction"].startswith("road>"))
    return [*q,*spread,*(x*road for x in spread)]


def support(rows):
    return {str(strict).lower():dict(total=len(group),
            nonempty=sum(sum(h[::2])>0 for h in group),
            expensive=sum(h[2]>0 for h in group),
            distinct=len({tuple(h) for h in group}))
            for strict in (False,True)
            for group in ([r["position"]["history"] for r in rows if r["strict"]==strict],)}


def train(rows):
    sham=permute(rows)
    def samples(r,h):
        p=r["position"]
        return {"position":{"x":vector(r,h),"rollouts":[q for k in TAILS for q in p["tails"][k]]}}
    return {key:fit([samples(r,None if key=="base" else h if key=="permuted" else r["position"]["history"])
                     for r,h in zip(rows,sham,strict=True)]) for key in NAMES}


def metrics(rows,models):
    results={}
    for r,h in zip(rows,permute(rows),strict=True):
        prefix=str(r["strict"]).lower()
        p=r["position"]
        use={k:int(predict(models[k],vector(r,None if k=="base" else h if k=="permuted" else p["history"]))>=MARGIN)
             for k in NAMES}
        for key in TAILS:
            cell=results.setdefault(prefix,{}).setdefault(key,dict(n=0,edits=Counter(),wins=Counter(),halves=[Counter(),Counter()]))
            cell["edits"].update(use)
            for i,pair in enumerate(p["tails"][key]):
                cell["n"]+=1
                for name,j in (dict(anchor=0,always=1)|use).items():
                    cell["wins"][name]+=pair[j][0]
                    cell["halves"][i//2][name]+=pair[j][0]
    return results


def ready(r):
    return all(cell["edits"]["history"]>=6 and
               cell["wins"]["history"]>max(cell["wins"][k] for k in ("anchor","base","permuted")) and
               all(h["history"]>=h["anchor"] for h in cell["halves"])
               for g in r.values() for cell in g.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=36947000)
    p.add_argument("--boards",type=int,default=60)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<1000 or a.boards%6: p.error("Use complete order blocks")
    docs=Path("docs")
    cat={j["id"]:j for j in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=PIN: raise ValueError("Wrong incumbent")
    meta=dict(seed=a.seed,boards=a.boards,tapes=TAPES,
              champion_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),
              simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),base=check_output(["git","rev-parse","HEAD"],text=True).strip())
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        census={}
        for f,shift in (("fit",0),("hold",2000)):
            jobs=[(a.seed+shift+i,i%6,j,b) for i in range(a.boards) for b in (False,True) for j in range(4)]
            census[f]=list(pool.map(census_job,jobs))
            print("census",f,len(census[f]),flush=True)
        gate,chosen=schedule(census)
        r=dict(meta=meta,gate=gate,census_sha256=core.write_raw(a.output.with_suffix(".census.json.gz"),census),
               labelled=bool(chosen),diagnostic_pass=False,
               plan_sha256=core.write_raw(a.output.with_suffix(".plan.json.gz"),chosen))
        print("frozen directions",gate["directions"],{k:len(v) for k,v in chosen.items()},flush=True)
        r["history_support"]={k:support(rows) for k,rows in chosen.items()}
        r["labelled"]=bool(chosen) and all(h["nonempty"]>=12 and h["expensive"]>=6 and h["distinct"]>=5
                                           for cells in r["history_support"].values() for h in cells.values())
        print("history support",r["history_support"],r["labelled"],flush=True)
        if r["labelled"]:
            z={}
            for f in ("fit","hold"):
                z[f]=list(pool.map(label,chosen[f]))
                print("labelled",f,len(z[f]),flush=True)
                if f=="fit":
                    models=train(z[f])
                    mp=a.output.with_suffix(".model.json")
                    save(mp,models)
            r.update(hold=metrics(z["hold"],models),model_sha256=sha256(mp.read_bytes()).hexdigest(),
                     rollouts_sha256=core.write_raw(a.output.with_suffix(".rollouts.json.gz"),z))
            r["diagnostic_pass"]=ready(r["hold"])
    save(a.output,r)
    print("done",r["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
