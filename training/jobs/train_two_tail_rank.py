"""Test if legal-action effects transfer between two strong continuation policies."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from collect_future_world_teacher import sampled_future
from collect_public_afterstate_menus import state
from collect_search_teacher import init
from diagnose_dice_variance import dice
from fit_dense_value import CONTROL,PIN
from planning_certified_finish import initial
from planning_winning_offer import policy
from simulator import Action
import train_coverage_first_rank as core
from train_distinct_turn_plans import memory
from train_expert_disagreement import fit,locked,predict,TAPES
from train_planning_v2 import save
from train_project_menu_rank import pay

TEACHER="planning-winning-offer-55"
TAILS=("incumbent","predecessor")
KINDS=("city","settlement","road","bank","buy","end")
CAP={"fit":16,"hold":12}
FLOOR={"fit":8,"hold":6}
MARGIN=.035
_OLD=None


def start(root,champ,graph,teacher):
    global _OLD
    init(root,champ,graph)
    _OLD=teacher


def make(*args):
    seed,order,seat,strict=args
    return core.source(*args),policy(seed*4+seat,seat,_OLD)


def advance(sim,shadow,seat,a):
    offset=len(sim.game.events)
    sim.advance(a)
    if hasattr(shadow,"observe"):
        shadow.observe(next(sim.game.resource_views(offset,(seat,))))


def capture(bot,shadow,v,a,i):
    if (v.phase!="main" or v.offer is not None or a not in v.actions or a.kind not in KINDS
        or not 3<=v.scores[v.seat]<=7 or max(v.scores)>=9):
        return None
    legal=[j for j in v.actions if j.kind in KINDS]
    if len({j.kind for j in legal})<2 or any(bot.score(v,j)>=100 for j in legal):
        return None
    teach=deepcopy(shadow)
    b=teach.choose(v)
    if b not in legal or b.kind==a.kind or locked(teach):
        return None
    origin=initial(v)
    af,bf=[state(v,origin if j.kind=="end" else pay(v,origin,j),j.kind=="buy") for j in (a,b)]
    if max(af[0],bf[0])>=10:
        return None
    x=[v.turn/100,v.scores[v.seat]/10,max(v.scores)/10,sum(v.hand)/12,
       (bot.score(v,b)-bot.score(v,a))/10,
       *(y-x for x,y in zip(af,bf,strict=True)),
       *(int(b.kind==k)-int(a.kind==k) for k in KINDS)]
    return dict(step=i,turn=v.turn,actions=[core.packed(a),core.packed(b)],x=x)


def census_job(args):
    seed,order,seat,strict=args
    sim,shadow=make(*args)
    menus={}
    for i in range(20000):
        if sim.game.winner is not None:
            return dict(seed=seed,order=order,seat=seat,strict=strict,menus=menus)
        bot,v=sim.decision()
        prior=locked(bot)
        a=bot.choose(v)
        if v.seat==seat and not prior and not locked(bot):
            q=capture(bot,shadow,v,a,i)
            if q:
                k=">".join(j[0] for j in q["actions"])
                menus.setdefault(k,q)
        advance(sim,shadow,seat,a)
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
                for r in rows:
                    ident=(r["seed"],r["seat"],r["strict"])
                    if ident in used: continue
                    seats.add(ident)
                    used.add(ident)
                    picks.append(r)
                    if len(seats)>=CAP[f]: break
                if len(seats)<FLOOR[f] or len({x[0] for x in seats})<FLOOR[f]//2:
                    return report,{}
        pools[f]=picks
    return report,pools if chosen else {}


def install_tail(sim,other,seat):
    sim.bots[seat]=other
    sim.observers=[(i,b.observe) for i,b in enumerate(sim.bots) if hasattr(b,"observe")]
    sim.observer_seats=tuple(i for i,_ in sim.observers)


def branch(sim,shadow,a,tape,seat,tail):
    s,side=deepcopy((sim,shadow),memory(sim))
    if tail=="predecessor":
        install_tail(s,side,seat)
    s.game.dice=dice(tape ^ 0x326D59)
    sampled_future(s.game,tape ^ 0x326D3A)
    s.game.validate(a)
    s.advance(a)
    for _ in range(20000):
        if s.game.winner is not None:
            return [int(s.game.winner==seat),s.game.turn]
        b,v=s.decision()
        s.advance(b.choose(v))
    raise ValueError("Unfinished continuation")


def label(r):
    sim,shadow=make(*(r[k] for k in ("seed","order","seat","strict")))
    p=r["position"]
    for i in range(p["step"]+1):
        bot,v=sim.decision()
        prior=locked(bot)
        a=bot.choose(v)
        if i<p["step"]:
            advance(sim,shadow,r["seat"],a)
    if v.seat!=r["seat"] or prior or locked(bot) or p!=capture(bot,shadow,v,a,i):
        raise ValueError("Exact source and observed teacher did not replay")
    k,args=p["actions"][1]
    b=Action(k,tuple(args))
    ti=((r["seed"]*4+r["seat"])*20000+i)*16
    keys=list(range(ti,ti+TAPES))
    y={k:[[branch(sim,shadow,j,t,r["seat"],k) for j in (a,b)] for t in keys] for k in TAILS}
    return {**r,"position":{**p,"tapes":keys,"tails":y}}


def train(rows,k):
    return fit([{**r,"position":{**r["position"],"rollouts":r["position"]["tails"][k]}} for r in rows])


def metrics(rows,models):
    results={}
    for name,strict in (("ordinary",False),("strict",True)):
        results[name]={}
        for k in TAILS:
            h=[Counter(n=0,anchor=0,always=0,robust=0,single=0) for _ in range(2)]
            edits=Counter(robust=0,single=0)
            for r in rows:
                if r["strict"]!=strict: continue
                p=r["position"]
                scores={key:predict(m,p["x"]) for key,m in models.items()}
                robust=int(min(scores.values())>=MARGIN)
                single=int(scores["incumbent"]>=MARGIN)
                edits.update(robust=robust,single=single)
                for i,pair in enumerate(p["tails"][k]):
                    t=h[int(i>=TAPES//2)]
                    t["n"]+=1
                    t["anchor"]+=pair[0][0]
                    t["always"]+=pair[1][0]
                    t["robust"]+=pair[robust][0]
                    t["single"]+=pair[single][0]
            results[name][k]=dict(edits=dict(edits),halves=[dict(q) for q in h])
    return results


def ready(r):
    return all(v["edits"]["robust"]>=6 and all(h["robust"]>h["anchor"] and h["robust"]>=h["single"]
                 for h in v["halves"]) for group in r.values() for v in group.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=34547000)
    p.add_argument("--boards",type=int,default=48)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<1000 or a.boards%6: p.error("Use complete order blocks")
    docs=Path("docs")
    cat={j["id"]:j for j in json.loads((docs/"bots.json").read_text())}
    champ,graph,old=[(docs/cat[k]["path"]).read_bytes() for k in (CONTROL,"graph-imitation",TEACHER)]
    if sha256(champ).hexdigest()!=PIN: raise ValueError("Wrong incumbent")
    meta=dict(seed=a.seed,boards=a.boards,tapes=TAPES,teacher=TEACHER,teacher_sha256=sha256(old).hexdigest(),
              champion_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),
              simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),base=check_output(["git","rev-parse","HEAD"],text=True).strip())
    with ProcessPoolExecutor(a.workers,initializer=start,initargs=(str(docs/"runtime"),json.loads(champ),graph,json.loads(old))) as pool:
        census={}
        for f,shift in (("fit",0),("hold",2000)):
            jobs=[(a.seed+shift+i,i%6,j,b) for i in range(a.boards) for b in (False,True) for j in range(4)]
            census[f]=list(pool.map(census_job,jobs))
            print("census",f,len(census[f]),flush=True)
        gate,chosen=schedule(census)
        r=dict(meta=meta,gate=gate,census_sha256=core.write_raw(a.output.with_suffix(".census.json.gz"),census),
               labelled=bool(chosen),diagnostic_pass=False)
        if chosen:
            z={}
            for f in ("fit","hold"):
                z[f]=list(pool.map(label,chosen[f]))
                print("labelled",f,len(z[f]),flush=True)
                if f=="fit":
                    models={k:train(z[f],k) for k in TAILS}
                    mp=a.output.with_suffix(".model.json")
                    save(mp,models)
            r.update(hold=metrics(z["hold"],models),model_sha256=sha256(mp.read_bytes()).hexdigest(),
                     rollouts_sha256=core.write_raw(a.output.with_suffix(".rollouts.json.gz"),z))
            r["diagnostic_pass"]=ready(r["hold"])
    save(a.output,r)
    print("done",r["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
