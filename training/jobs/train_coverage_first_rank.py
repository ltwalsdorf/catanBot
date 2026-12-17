"""Gate paired terminal learning on board-disjoint, outcome-free move coverage."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from collect_search_teacher import init
from fit_dense_value import CONTROL,PIN
from planning_certified_finish import initial,score
from planning_economy_beam import access
from planning_v2 import production
from run import Simulation
from simulator import COSTS,bank_rate
import train_discard_horizon as core
from train_expert_disagreement import branch,fit as ridge_fit,locked,outcomes,passes,TAPES
from train_planning_v2 import save
from train_project_menu_rank import min_deficit,pay
import validate_strong as standard

KINDS=("city","settlement","road","bank","buy","end")
FEATURES=("turn","own_score","rival_score","production","hand",
          *("delta:"+k for k in ("point","yield","access","hand","port",
                "city_gap","settlement_gap","road_gap","buy_gap","discard_exposure","development_purchase")),
          *("choose:"+k for k in KINDS),"score_delta")
EXPLICIT=slice(5,16)
FLOORS={"fit":12,"hold":8}
CAPS={"fit":16,"hold":12}
MAX_DIRECTIONS=2


def packed(a):
    return [a.kind,list(a.args)]


def signature(v,a,root):
    node=root if a.kind=="end" else pay(v,root,a)
    p=v.seat
    return (score(node,p),
            sum(production(v.board,node.buildings,v.robber)[p]),
            len(access(node.buildings,node.roads,p)),
            sum(node.hand),sum(4-bank_rate(v.board.ports,node.buildings,p,r) for r in range(5)),
            *(min_deficit(node.hand,COSTS[k]) for k in ("city","settlement","road","buy")),
            int(sum(node.hand)>7),int(a.kind=="buy"))


def capture(bot,v,a,known,step):
    if (v.phase!="main" or v.offer is not None or max(v.scores)>=9
        or not 3<=v.scores[v.seat]<=7 or a.kind not in KINDS or a not in v.actions):
        return {}
    kinds={k.kind for k in v.actions if k.kind in KINDS}
    want={k for k in kinds if a.kind!=k and a.kind+">"+k not in known}
    if not want:
        return {}
    values=[(bot.score(v,b),b) for b in v.actions if b.kind in KINDS]
    if any(s>=100 for s,b in values):
        return {}
    root=initial(v)
    av=signature(v,a,root)
    if av[0]>=10:
        return {}
    head=[v.turn/100,v.scores[v.seat]/10,max(s for i,s in enumerate(v.scores) if i!=v.seat)/10,
          av[1],sum(v.hand)/12]
    base=bot.score(v,a)
    data={}
    for k in sorted(want):
        s,b=max((z for z in values if z[1].kind==k), key=lambda z:(z[0],z[1].args))
        bv=signature(v,b,root)
        delta=[y-x for x,y in zip(av,bv,strict=True)]
        if bv[0]>=10 or not any(abs(x)>1e-7 for x in delta):
            continue
        direction=a.kind+">"+k
        data[direction]=dict(step=step,turn=v.turn,actions=[packed(a),packed(b)],
                 x=[*head,*delta,*(int(k==j)-int(a.kind==j) for j in KINDS),(s-base)/10])
    return data


def source(seed,order,seat,strict):
    return Simulation(seed,core.seats_for(core._INCUMBENT,seed,seat,standard.ORDERS[order],strict),
                      resource_observers=True)


def census_job(args):
    seed,order,seat,strict=args
    sim=source(*args)
    menus={}
    for step in range(20000):
        if sim.game.winner is not None:
            return dict(seed=seed,order=order,seat=seat,strict=strict,menus=menus)
        bot,v=sim.decision()
        prior=locked(bot)
        a=bot.choose(v)
        if v.seat==seat and not prior and not locked(bot):
            menus.update(capture(bot,v,a,menus,step))
        sim.advance(a)
    raise RuntimeError("Unfinished census source")


def rows_by_direction(rows):
    by={}
    for r in rows:
        for d,p in r["menus"].items():
            by.setdefault(d,{}).setdefault(r["strict"],[]).append(
                {**{k:r[k] for k in ("seed","order","seat","strict")},"eligible":1,"position":p,"direction":d})
    return by


def diversity(rows):
    return sum(any(abs(q["position"]["x"][i]-rows[0]["position"]["x"][i])>1e-7 for q in rows[1:])
               for i in range(EXPLICIT.start, EXPLICIT.stop)) if rows else 0


def distinct_boards(rows):
    return len({r["seed"] for r in rows})


def count(by):
    return {d:{"strict" if s else "ordinary":dict(positions=len(v),boards=distinct_boards(v),
                                                varying_features=diversity(v))
               for s,v in sorted(g.items())} for d,g in sorted(by.items())}


def supported(g,fold):
    return all(len(g.get(s,()))>=FLOORS[fold] and distinct_boards(g.get(s,()))>=FLOORS[fold]//2
                and (fold!="fit" or diversity(g.get(s,()))>=2) for s in (False,True))


def schedule(pools):
    f,h=(rows_by_direction(pools[k]) for k in ("fit","hold"))
    # Pick directions using fit coverage only; insufficient untouched coverage cancels the run.
    chosen=sorted((d for d,g in f.items() if supported(g,"fit")),
                  key=lambda d:(-min(len(f[d][s]) for s in (False,True)),d))[:MAX_DIRECTIONS]
    audit={"fit_census":count(f),"hold_census":count(h),"directions":chosen}
    if not chosen or not all(supported(h.get(d,{}),"hold") for d in chosen):
        return audit,{}
    jobs={}
    for fold,by in (("fit",f),("hold",h)):
        selected=[]
        used=set()
        for direction in chosen:
            for strict in (False,True):
                def key(r):
                    return sha256(f'{r["seed"]}/{r["seat"]}/{r["strict"]}/{direction}'.encode()).digest()
                # Spread sampled positions across boards before taking a second seat.
                queue=sorted(by[direction][strict],key=key)
                first,second,seen=[],[],set()
                for r in queue:
                    (first if r["seed"] not in seen else second).append(r)
                    seen.add(r["seed"])
                n=0
                for r in first+second:
                    identity=(r["seed"],r["seat"],strict,r["position"]["step"])
                    if identity in used:
                        continue
                    selected.append(r)
                    used.add(identity)
                    n+=1
                    if n>=CAPS[fold]:
                        break
                if n<FLOORS[fold]:
                    return audit,{}
        jobs[fold]=selected
    return audit,jobs


def label_job(row):
    seed,order,seat,strict=(row[k] for k in ("seed","order","seat","strict"))
    sim=source(seed,order,seat,strict)
    expect=row["position"]
    for step in range(expect["step"]+1):
        if sim.game.winner is not None:
            raise ValueError("Census replay ended too early")
        bot,v=sim.decision()
        prior=locked(bot)
        a=bot.choose(v)
        if step!=expect["step"]:
            sim.advance(a)
    if v.seat!=seat or prior or locked(bot) or capture(bot,v,a,{},step).get(row["direction"])!=expect:
        raise ValueError("Legal decision and features did not reproduce")
    b=next(j for j in v.actions if packed(j)==expect["actions"][1])
    # Simulation's source RNG is cloned, then replaced on both branches.
    memo={id(model):model for bot0 in sim.bots
          if (model:=getattr(getattr(bot0,"bot",bot0),"model",None)) is not None}
    base=((seed*4+seat)*20000+step)*16
    tapes=list(range(base,base+TAPES))
    return {**row,"position":{**expect,"tapes":tapes,
                             "rollouts":[[branch(sim,memo,j,k,seat) for j in (a,b)] for k in tapes]}}


def metrics(rows,model):
    return {tag:outcomes([r for r in rows if r["strict"]==s],model)
            for tag,s in (("ordinary",False),("strict",True))}


def write_raw(path,data):
    with path.open("wb") as raw,gzip.GzipFile(fileobj=raw,mode="wb",mtime=0,filename="") as g:
        g.write(json.dumps(data,separators=(",",":")).encode())
    return sha256(path.read_bytes()).hexdigest()


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seed",type=int,default=33147000)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--boards",type=int,default=36)
    a=p.parse_args()
    if not 0<a.boards<1000 or a.boards%6:
        p.error("Use complete opponent-order rotations")
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    champ=(docs/cat[CONTROL]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=PIN:
        raise ValueError("Wrong incumbent")
    meta=dict(seed=a.seed,boards=a.boards,tapes=TAPES,fit_floor=FLOORS["fit"],hold_floor=FLOORS["hold"],
              base=check_output(["git","rev-parse","HEAD"],text=True).strip(),champion=CONTROL,champion_sha256=PIN,
              graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        data={}
        for fold,offset in (("fit",0),("hold",2000)):
            jobs=[(a.seed+offset+i,i%6,s,strict) for i in range(a.boards) for strict in (False,True) for s in range(4)]
            data[fold]=[]
            for i,row in enumerate(pool.map(census_job,jobs),1):
                data[fold].append(row)
                if i%48==0:
                    print("census",fold,i,"of",len(jobs),flush=True)
        gate,selected=schedule(data)
        digest=write_raw(a.output.with_suffix(".census.json.gz"),data)
        report=dict(meta=meta,gate=gate,census_sha256=digest,opened_terminal_rollouts=bool(selected),diagnostic_pass=False)
        print("gate",gate["directions"],{k:len(v) for k,v in selected.items()},flush=True)
        if selected:
            labelled={}
            for fold in ("fit","hold"):
                labelled[fold]=[]
                for i,row in enumerate(pool.map(label_job,selected[fold]),1):
                    labelled[fold].append(row)
                    if i%8==0:
                        print("label",fold,i,"of",len(selected[fold]),flush=True)
                if fold=="fit":
                    model=ridge_fit(labelled["fit"])
                    model.update(threshold=.02,features=FEATURES,directions=gate["directions"])
                    m=a.output.with_suffix(".model.json")
                    save(m,model)
            fit,hold=(metrics(labelled[k],model) for k in ("fit","hold"))
            report.update(fit=fit,hold=hold,diagnostic_pass=passes(hold),
                          model_sha256=sha256(m.read_bytes()).hexdigest(),
                          rollout_sha256=write_raw(a.output.with_suffix(".rollouts.json.gz"),labelled))
    save(a.output,report)
    print("done",report["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
