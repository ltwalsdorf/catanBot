"""Fit legal-move effects on identical positions with two future trading regimes."""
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


census_job=core.census_job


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
    q=core.capture(bot,v,a,{},i)
    if v.seat!=r["seat"] or prior or locked(bot) or p!=q.get(r["direction"]):
        raise ValueError("Exact incumbent prefix did not replay")
    k,args=p["actions"][1]
    b=Action(k,tuple(args))
    ti=(((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i)*16
    keys=list(range(ti,ti+TAPES))
    y={k:[[branch(sim,j,t,r["seat"],k,r["strict"]) for j in (a,b)] for t in keys] for k in TAILS}
    return {**r,"position":{**p,"tapes":keys,"tails":y}}


def train(rows,k):
    def samples(p):
        if k=="pooled":
            return [q for key in TAILS for q in p["tails"][key]]
        return p["tails"][k]
    return fit([{**r,"position":{**r["position"],"rollouts":samples(r["position"])}} for r in rows])


def metrics(rows,models):
    results={}
    for name,strict in (("ordinary",False),("strict",True)):
        results[name]={}
        for k in TAILS:
            h=[Counter(n=0,anchor=0,always=0,robust=0,pooled=0) for _ in range(2)]
            edits=Counter(robust=0,pooled=0)
            for r in rows:
                if r["strict"]!=strict: continue
                p=r["position"]
                scores={key:predict(m,p["x"]) for key,m in models.items()}
                robust=int(min(scores[k] for k in TAILS)>=MARGIN)
                pooled=int(scores["pooled"]>=MARGIN)
                edits.update(robust=robust,pooled=pooled)
                for i,pair in enumerate(p["tails"][k]):
                    t=h[int(i>=TAPES//2)]
                    t["n"]+=1
                    t["anchor"]+=pair[0][0]
                    t["always"]+=pair[1][0]
                    t["robust"]+=pair[robust][0]
                    t["pooled"]+=pair[pooled][0]
                    t["vetoes_anchor"]+=pair[0][2]
                    t["vetoes_always"]+=pair[1][2]
                    t["vetoes_robust"]+=pair[robust][2]
            results[name][k]=dict(edits=dict(edits),halves=[dict(q) for q in h])
    return results


def ready(r):
    return all(v["edits"]["robust"]>=6 and all(h["robust"]>h["anchor"] and h["robust"]>=h["pooled"]
                 for h in v["halves"]) for group in r.values() for v in group.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=36847000)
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
        if chosen:
            z={}
            for f in ("fit","hold"):
                z[f]=list(pool.map(label,chosen[f]))
                print("labelled",f,len(z[f]),flush=True)
                if f=="fit":
                    models={k:train(z[f],k) for k in (*TAILS,"pooled")}
                    mp=a.output.with_suffix(".model.json")
                    save(mp,models)
            r.update(hold=metrics(z["hold"],models),model_sha256=sha256(mp.read_bytes()).hexdigest(),
                     rollouts_sha256=core.write_raw(a.output.with_suffix(".rollouts.json.gz"),z))
            r["diagnostic_pass"]=ready(r["hold"])
    save(a.output,r)
    print("done",r["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
