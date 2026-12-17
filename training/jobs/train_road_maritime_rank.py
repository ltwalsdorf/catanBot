"""Learn to rank midgame paid roads against payable maritime conversions."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from copy import deepcopy
from collect_future_world_teacher import sampled_future
from diagnose_dice_variance import dice
from planning_v2 import production
import json
from pathlib import Path
from subprocess import check_output

from collect_search_teacher import init
from fit_dense_value import CONTROL,PIN
from planning_certified_finish import initial
from planning_economy_beam import access
from simulator import COSTS,bank_rate,longest_road
from dataclasses import replace
import train_coverage_first_rank as core
from train_expert_disagreement import fit,locked,passes,TAPES
from train_planning_v2 import save
from train_project_menu_rank import pay,rates

DIRECTIONS=("road>bank","bank>road")
BASE=core.FEATURES
EXTRAS=("road_delta_reachable_settlements","road_delta_port_sites","road_delta_trail_length",
        "remaining_road_pieces","road_best_discount_potential","road_orientation",
        "maritime_rate","maritime_received_income","maritime_paid_income",
        "delta_city_fund_one_nonseven","delta_settlement_fund_one_nonseven",
        "delta_buy_fund_one_nonseven","available_port_discount")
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


def road_targets(v,root,road_state):
    p=v.seat
    return set(access(road_state.buildings,road_state.roads,p))-set(access(root.buildings,root.roads,p))


def projected_port(v,node,targets):
    p=v.seat
    rates=tuple(bank_rate(v.board.ports,node.buildings,p,i) for i in range(5))
    best=0.
    incomes=production(v.board,node.buildings,v.robber)[p]
    count=0
    for site in targets:
        buildings=list(node.buildings)
        buildings[site]=(p,1)
        possible=[bank_rate(v.board.ports,buildings,p,i) for i in range(5)]
        if any(b<a for a,b in zip(rates,possible,strict=True)):
            count+=1
            best=max(best,sum(x*(1/b-1/a) for x,a,b in zip(incomes,rates,possible,strict=True)))
    return count,best


def realize(bot,v,a,seen,step):
    other={"road":"bank","bank":"road"}.get(a.kind)
    if other is None:
        return {}
    direction=a.kind+">"+other
    if direction in seen:
        return {}
    skip={a.kind+">"+k for k in core.KINDS if k!=other}
    row=core.capture(bot,v,a,skip,step).get(direction)
    if row is None:
        return {}
    b=next(j for j in v.actions if core.packed(j)==row["actions"][1])
    state=initial(v)
    left,right=(pay(v,state,j) for j in (a,b))
    road_state=left if a.kind=="road" else right
    bank=a if a.kind=="bank" else b
    p=v.seat
    targets=road_targets(v,state,road_state)
    count,best=projected_port(v,road_state,targets)
    trail=longest_road(road_state.buildings,road_state.roads,p)-longest_road(state.buildings,state.roads,p)
    old,new=(funding(v,j,v.development_remaining) for j in (left,right))
    give,receive=bank.args
    income=production(v.board,state.buildings,v.robber)[p]
    rate=bank_rate(v.board.ports,state.buildings,p,give)
    f=[len(targets),count,trail,(15-state.roads.count(p))/15,best,int(b.kind=="road"),
       rate/4,income[receive],income[give],*(y-x for x,y in zip(old,new,strict=True)),(4-rate)/2]
    return {direction:{**row,"x":row["x"]+f,"target_sites":sorted(targets)}}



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


def branch(sim,memo,action,key,seat,targets):
    """Continue incumbent after the paired move; observe actual near-term upgrades."""
    s=deepcopy(sim,dict(memo))
    s.game.dice=dice(key ^ 0x695315D91)
    sampled_future(s.game,key ^ 0xDE315F811)
    g=s.game
    start=g.turn
    base=[g.rate(seat,i) for i in range(5)]
    first=[None,None,None]
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),g.turn],first
        if action is None:
            bot,v=s.decision()
            action=bot.choose(v)
        observe=g.turn<=start+8 and g.actor==seat and action.kind=="settlement"
        s.advance(action)
        if observe:
            if first[0] is None:
                first[0]=g.turn
            if first[1] is None and action.args[0] in targets:
                first[1]=g.turn
            if first[2] is None and any(g.rate(seat,i)<q for i,q in enumerate(base)):
                first[2]=g.turn
        action=None
    raise RuntimeError("Unfinished terminal continuation")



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
    data=[[branch(sim,memo,j,key,seat,entry["target_sites"]) for j in (a,b)] for key in tapes]
    return {**row,"position":{**entry,"tapes":tapes,
                             "rollouts":[[v[0] for v in pair] for pair in data],
                             "construction":[[v[1] for v in pair] for pair in data]}}


def compact(rows):
    return [{**r,"position":{**r["position"],"x":r["position"]["x"][:len(BASE)]}} for r in rows]


def fit_models(rows):
    models={}
    for k,data,names in (("compact",compact(rows),BASE),("network",rows,FEATURES)):
        m=fit(data)
        m.update(threshold=.02,features=names,directions=DIRECTIONS)
        models[k]=m
    return models


def comparisons(rows,models):
    return {k:core.metrics(compact(rows) if k=="compact" else rows,m) for k,m in models.items()}


def ready(metrics):
    c,p=(metrics[k] for k in ("compact","network"))
    return passes(p) and all(sum(h["ranked"] for h in p[s]["halves"])>=
        sum(h["ranked"] for h in c[s]["halves"]) for s in ("ordinary","strict"))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seed",type=int,default=33447000)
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
