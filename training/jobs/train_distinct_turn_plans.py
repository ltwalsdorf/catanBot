"""Label new deterministic two-action endpoints against first-move-only and incumbent."""
from argparse import ArgumentParser
from collections import Counter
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
from planning_certified_finish import advance,initial,score,steps
from planning_economy_beam import access
from planning_v2 import production
from simulator import Action,COSTS,bank_rate
import train_coverage_first_rank as core
from train_expert_disagreement import fit,locked,predict
from train_planning_v2 import save
from train_project_menu_rank import min_deficit

KINDS=("road","bank","city","settlement","end")
DIRECTIONS=("bank>point","road>settlement")
TAPES=4
MARGIN=.03


def memory(sim):
    return {id(x):x for bot in sim.bots if (x:=getattr(getattr(bot,"bot",bot),"model",None)) is not None}


def raw_plans(v,a):
    start=initial(v)
    p=v.seat
    orig_access=set(access(start.buildings,start.roads,p))
    present=set(v.actions)
    for b in v.actions:
        if b.kind not in ("bank","road") or b==a:
            continue
        after=advance(start,p,v.board,b)
        for c in steps(after,p,v.board,bank=False):
            if b.kind=="bank" and c.kind in ("city","settlement") and c not in present:
                yield "bank>point",b,c,advance(after,p,v.board,c)
            if b.kind=="road" and c.kind=="settlement" and c.args[0] not in orig_access:
                yield "road>settlement",b,c,advance(after,p,v.board,c)


def deterministic_incumbent(sim,a):
    s=deepcopy(sim,memory(sim))
    g=s.game
    initial_turn=g.turn
    actions=[]
    for _ in range(36):
        if a.kind not in KINDS:
            return None
        s.advance(a)
        actions.append(core.packed(a))
        if g.winner is not None:
            return None
        if g.turn!=initial_turn:
            return actions
        bot,v=s.decision()
        if locked(bot):
            return None
        a=bot.choose(v)
        if locked(bot):
            return None
    return None


def capture(sim,v,a,seen,i):
    if v.phase!="main" or v.offer is not None or a.kind not in KINDS or not(3<=v.scores[v.seat]<=7) or max(v.scores)>=9:
        return {},()
    plans=[q for q in raw_plans(v,a) if q[0] not in seen]
    if not plans:
        return {},()
    audit=set("possible:"+d for d,*_ in plans)
    base=deterministic_incumbent(sim,a)
    if base is None:
        return {},audit|{"stochastic_or_locked"}
    p=v.seat
    start=initial(v)
    t=tuple(production(v.board,start.buildings,v.robber)[p])
    menus={}
    for d,b,c,s in plans:
        if core.packed(c) in base or score(s,p)>=10:
            audit.add("dedup:"+d)
            continue
        rate=tuple(production(v.board,s.buildings,v.robber)[p])
        disc=sum(4-bank_rate(v.board.ports,s.buildings,p,j) for j in range(5))
        feature=[v.turn/100,v.scores[p]/10,max(v.scores)/10,sum(start.hand)/12,len(base)/10,
                 sum(rate)-sum(t),sum(s.hand)-sum(start.hand),len(access(s.buildings,s.roads,p)),
                 disc,*(min_deficit(s.hand,COSTS[k]) for k in ("city","settlement","road","buy")),
                 *[rate[j]-t[j] for j in range(4)],int(c.kind=="city"),int(d=="road>settlement")]
        packed=[core.packed(x) for x in (a,b,c)]
        priority=(sum(rate)-sum(t),disc,sum(s.hand),str(packed))
        if d not in menus or priority>menus[d][0]:
            menus[d]=(priority,{"step":i,"turn":v.turn,"actions":packed,"prefix":base,"x":feature})
    for d in menus: audit.add("retained:"+d)
    return {d:z[1] for d,z in menus.items()},audit


def census_job(args):
    seed,order,seat,strict=args
    sim=core.source(*args)
    menus={}
    evidence=set()
    for i in range(20000):
        if sim.game.winner is not None or len(menus)==len(DIRECTIONS):
            return dict(seed=seed,order=order,seat=seat,strict=strict,menus=menus,evidence=sorted(evidence))
        bot,v=sim.decision()
        prior=locked(bot)
        a=bot.choose(v)
        if v.seat==seat and not prior and not locked(bot):
            found,ev=capture(sim,v,a,menus,i)
            evidence.update(ev)
            menus.update(found)
        sim.advance(a)
    raise ValueError("Unfinished source")


def branch(sim,seq,tape,seat):
    s=deepcopy(sim,memory(sim))
    g=s.game
    g.dice=dice(tape ^ 0x322909)
    sampled_future(g,tape ^ 0x322DE7)
    for a in seq:
        if g.actor!=seat:
            raise ValueError("Forced plan source lost turn")
        g.validate(a)
        s.advance(a)
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),g.turn]
        bot,v=s.decision()
        s.advance(bot.choose(v))
    raise ValueError("Unfinished terminal")


def label(r):
    sim=core.source(*(r[k] for k in ("seed","order","seat","strict")))
    p=r["position"]
    for i in range(p["step"]+1):
        bot,v=sim.decision()
        prior=locked(bot)
        a=bot.choose(v)
        if i<p["step"]:
            sim.advance(a)
    if v.seat!=r["seat"] or prior or locked(bot) or p!=capture(sim,v,a,{},i)[0].get(r["direction"]):
        raise ValueError("Exact plan replay did not match")
    anchor,first,target=[Action(k,tuple(args)) for k,args in p["actions"]]
    ti=((r["seed"]*4+r["seat"])*20000+i)*16
    tapes=list(range(ti,ti+TAPES))
    return {**r,"position":{**p,"tapes":tapes,"rollouts":[[branch(sim,seq,t,r["seat"])
                    for seq in ((anchor,),(first,),(first,target))] for t in tapes]}}


def fit_pair(rows,control):
    def pair(p):
        return {**p,"rollouts":[[s[control],s[2]] for s in p["rollouts"]]}
    return fit([{**r,"position":pair(r["position"])} for r in rows])


def metrics(rows,models):
    audit={}
    for tag,strict in (("ordinary",False),("strict",True)):
        c=Counter(windows=0,edits=0,incumbent=0,first_only=0,bundle=0,learned=0)
        halves=[Counter(n=0,incumbent=0,learned=0) for _ in range(2)]
        for r in rows:
            if r["strict"]!=strict:
                continue
            p=r["position"]
            edit=all(predict(m,p["x"])>=MARGIN for m in models.values())
            c["windows"]+=1
            c["edits"]+=edit
            for idx,t in enumerate(p["rollouts"]):
                for k,a in zip(("incumbent","first_only","bundle"),t,strict=True):
                    c[k]+=a[0]
                c["learned"]+=t[2 if edit else 0][0]
                h=halves[idx//2]
                h["n"]+=1
                h["incumbent"]+=t[0][0]
                h["learned"]+=t[2 if edit else 0][0]
        audit[tag]=dict(counts=dict(c),halves=[dict(h) for h in halves])
    return audit


def ready(r):
    return all(v["counts"]["edits"]>=6 and all(h["learned"]>h["incumbent"] for h in v["halves"])
               and v["counts"]["bundle"]>v["counts"]["first_only"] for v in r.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=34147000)
    p.add_argument("--boards",type=int,default=24)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<1000 or a.boards%6:
        p.error("Use complete order blocks")
    docs=Path("docs")
    cat={j["id"]:j for j in json.loads((docs/"bots.json").read_text())}
    champion=(docs/cat[CONTROL]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champion).hexdigest()!=PIN:
        raise ValueError("Wrong incumbent")
    meta=dict(seed=a.seed,boards=a.boards,tapes=TAPES,champion_sha256=PIN,
              graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),base=check_output(["git","rev-parse","HEAD"],text=True).strip())
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champion),graph)) as pool:
        census={}
        for f,shift in (("fit",0),("hold",2000)):
            jobs=[(a.seed+shift+i,i%6,s,b) for i in range(a.boards) for b in (False,True) for s in range(4)]
            census[f]=list(pool.map(census_job,jobs))
            print("census",f,len(census[f]),flush=True)
        gate,chosen=core.schedule(census)
        report=dict(meta=meta,gate=gate,census_sha256=core.write_raw(a.output.with_suffix(".census.json.gz"),census),
                    labelled=bool(chosen),diagnostic_pass=False)
        if chosen:
            z={}
            for f in ("fit","hold"):
                z[f]=list(pool.map(label,chosen[f]))
                print("labelled",f,len(z[f]),flush=True)
                if f=="fit":
                    models={k:fit_pair(z[f],i) for i,k in enumerate(("incumbent","first_only"))}
                    mp=a.output.with_suffix(".model.json")
                    save(mp,models)
            report.update(rollouts_sha256=core.write_raw(a.output.with_suffix(".rollouts.json.gz"),z),
                          model_sha256=sha256(mp.read_bytes()).hexdigest(),hold=metrics(z["hold"],models))
            report["diagnostic_pass"]=ready(report["hold"])
    save(a.output,report)
    print("done",report["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
