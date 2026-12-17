"""Learn when a legal development purchase is preferable to an affordable point."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from collect_search_teacher import init
from fit_dense_value import CONTROL,PIN
from planning_certified_finish import initial
from planning_economy_beam import access
from simulator import COSTS
import train_coverage_first_rank as core
from train_expert_disagreement import branch,fit,locked,passes,TAPES
from train_planning_v2 import save
from train_project_menu_rank import pay,rates

DIRECTIONS=("city>buy","settlement>buy")
BASE=core.FEATURES
EXTRAS=("own_knights_played","own_knights_held","knights_held_mature","own_passive_points",
        "army_gap","road_award","army_award","development_deck_depth",
        "delta_city_fund_one_nonseven","delta_settlement_fund_one_nonseven",
        "delta_next_buy_fund_one_nonseven","current_city_funded","current_settlement_funded")
FEATURES=BASE+EXTRAS


def funding(v,node,deck):
    """Unconditional probability mass of funding a legal project on a non-seven roll.

    Freeze buildings, robber and supplies. Do not infer card identities or future trading.
    """
    seat=v.seat
    ok=((seat,1) in node.buildings and node.buildings.count((seat,2))<4,
        bool(access(node.buildings,node.roads,seat)),deck>0)
    totals=[0,0,0]
    for weight,gains,_ in rates(v,node):
        if weight==6:
            continue
        hand=[a+b for a,b in zip(node.hand,gains,strict=True)]
        for i,k in enumerate(("city","settlement","buy")):
            if ok[i] and all(a>=b for a,b in zip(hand,COSTS[k],strict=True)):
                totals[i]+=weight
    return [x/36 for x in totals]


def realize(bot,v,a,seen,step):
    direction=a.kind+">buy"
    if direction not in DIRECTIONS or direction in seen:
        return {}
    skip={a.kind+">"+k for k in core.KINDS if k!="buy"}
    row=core.capture(bot,v,a,skip,step).get(direction)
    if row is None:
        return {}
    buy=next(j for j in v.actions if core.packed(j)==row["actions"][1])
    state=initial(v)
    left,right=(pay(v,state,j) for j in (a,buy))
    p=v.seat
    old,new=funding(v,left,v.development_remaining),funding(v,right,v.development_remaining-1)
    gap=max(0,max(3,1+max(q for i,q in enumerate(v.knights_played) if i!=p))-v.knights_played[p])
    f=[v.knights_played[p]/6,sum(k=="knight" for k,_ in v.development)/4,
       sum(k=="knight" and t<v.turn for k,t in v.development)/4,
       sum(k=="point" for k,_ in v.development)/5,gap/6,
       int(v.road_award==p),int(v.army_award==p),v.development_remaining/25,
       *(y-x for x,y in zip(old,new,strict=True)),
       int(any(j.kind=="city" for j in v.actions)),int(any(j.kind=="settlement" for j in v.actions))]
    return {direction:{**row,"x":row["x"]+f}}


def census_job(args):
    seed,order,seat,strict=args
    sim=core.source(*args)
    menus={}
    for step in range(20000):
        if len(menus)==len(DIRECTIONS) or sim.game.winner is not None:
            return dict(seed=seed,order=order,seat=seat,strict=strict,menus=menus)
        bot,v=sim.decision()
        prior=locked(bot)
        a=bot.choose(v)
        if v.seat==seat and not prior and not locked(bot):
            menus.update(realize(bot,v,a,menus,step))
        sim.advance(a)
    raise RuntimeError("Unfinished census source")


def gate(census):
    audit,chosen=core.schedule(census)
    if set(audit["directions"])!=set(DIRECTIONS):
        return audit,{}
    return audit,chosen


def label_job(row):
    seed,order,seat,strict=(row[k] for k in ("seed","order","seat","strict"))
    sim=core.source(seed,order,seat,strict)
    entry=row["position"]
    for step in range(entry["step"]+1):
        if sim.game.winner is not None:
            raise RuntimeError("Source replay ended before the chosen move")
        bot,v=sim.decision()
        prior=locked(bot)
        a=bot.choose(v)
        if step!=entry["step"]:
            sim.advance(a)
    if (v.seat!=seat or prior or locked(bot) or realize(bot,v,a,{},step).get(row["direction"])!=entry):
        raise ValueError("Exact legal actions and features did not replay")
    b=next(j for j in v.actions if core.packed(j)==entry["actions"][1])
    memo={id(m):m for bot0 in sim.bots if (m:=getattr(getattr(bot0,"bot",bot0),"model",None)) is not None}
    start=((seed*4+seat)*20000+step)*16
    tapes=list(range(start,start+TAPES))
    return {**row,"position":{**entry,"tapes":tapes,
                             "rollouts":[[branch(sim,memo,j,key,seat) for j in (a,b)] for key in tapes]}}


def compact(rows):
    return [{**r,"position":{**r["position"],"x":r["position"]["x"][:len(BASE)]}} for r in rows]


def fit_models(rows):
    models={}
    for k,data,names in (("compact",compact(rows),BASE),("purchase",rows,FEATURES)):
        m=fit(data)
        m.update(threshold=.02,features=names,directions=DIRECTIONS)
        models[k]=m
    return models


def comparisons(rows,models):
    return {k:core.metrics(compact(rows) if k=="compact" else rows,m) for k,m in models.items()}


def ready(metrics):
    c,p=(metrics[k] for k in ("compact","purchase"))
    return passes(p) and all(sum(h["ranked"] for h in p[s]["halves"])>=
        sum(h["ranked"] for h in c[s]["halves"]) for s in ("ordinary","strict"))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seed",type=int,default=33247000)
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
    meta=dict(seed=a.seed,boards=a.boards,tapes=TAPES,directions=DIRECTIONS,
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
        support,selected=gate(data)
        digest=core.write_raw(a.output.with_suffix(".census.json.gz"),data)
        report=dict(meta=meta,gate=support,census_sha256=digest,opened_terminal_rollouts=bool(selected),diagnostic_pass=False)
        print("gate",support["directions"],{k:len(v) for k,v in selected.items()},flush=True)
        if selected:
            labelled={}
            for fold in ("fit","hold"):
                labelled[fold]=[]
                for i,row in enumerate(pool.map(label_job,selected[fold]),1):
                    labelled[fold].append(row)
                    if i%8==0:
                        print("label",fold,i,"of",len(selected[fold]),flush=True)
                if fold=="fit":
                    models=fit_models(labelled["fit"])
                    m=a.output.with_suffix(".model.json")
                    save(m,models)
            fold_metrics={k:comparisons(labelled[k],models) for k in ("fit","hold")}
            report.update(**fold_metrics,diagnostic_pass=ready(fold_metrics["hold"]),
                          model_sha256=sha256(m.read_bytes()).hexdigest(),
                          rollout_sha256=core.write_raw(a.output.with_suffix(".rollouts.json.gz"),labelled))
    save(a.output,report)
    print("done",report["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
