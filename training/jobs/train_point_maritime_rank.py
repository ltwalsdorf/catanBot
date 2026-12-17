"""Learn whether to postpone construction for an immediately payable maritime trade."""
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
from simulator import COSTS,bank_rate,covers
import train_coverage_first_rank as core
from train_expert_disagreement import fit,locked,passes,TAPES
from train_planning_v2 import save
from train_project_menu_rank import pay,rates

DIRECTIONS=("city>bank","settlement>bank")
BASE=core.FEATURES
EXTRAS=("preserves_original_recipe","effective_rate","receive_income","give_income",
        "receive_bank","give_bank","receive_hand_before","give_hand_before",
        "delta_city_fund_one_nonseven","delta_settlement_fund_one_nonseven",
        "delta_buy_fund_one_nonseven","current_city_funded","current_settlement_funded")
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
    direction=a.kind+">bank"
    if direction not in DIRECTIONS or direction in seen:
        return {}
    skip={a.kind+">"+k for k in core.KINDS if k!="bank"}
    row=core.capture(bot,v,a,skip,step).get(direction)
    if row is None:
        return {}
    bank=next(j for j in v.actions if core.packed(j)==row["actions"][1])
    state=initial(v)
    left,right=(pay(v,state,j) for j in (a,bank))
    p=v.seat
    old,new=(funding(v,j,v.development_remaining) for j in (left,right))
    give,receive=bank.args
    income=production(v.board,v.buildings,v.robber)[p]
    f=[int(covers(right.hand,COSTS[a.kind])),bank_rate(v.board.ports,v.buildings,p,give)/4,
       income[receive],income[give],v.bank[receive]/19,v.bank[give]/19,
       v.hand[receive]/12,v.hand[give]/12,*(y-x for x,y in zip(old,new,strict=True)),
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


def branch(sim,memo,action,key,seat,original):
    """Return terminal result and actual construction at the original and next own turns."""
    s=deepcopy(sim,dict(memo))
    s.game.dice=dice(key ^ 0x694314D91)
    sampled_future(s.game,key ^ 0xDE314F811)
    start=s.game.turn
    # Increment on seeing successive own-turn clocks; intervening trading responses
    # cannot build. Store first own construction only to separate churn from deferral.
    next_own=None
    first=None
    original_first=None
    for _ in range(20000):
        g=s.game
        if g.winner is not None:
            return [int(g.winner==seat),g.turn],[first,original_first,next_own]
        if action is None:
            b,v=s.decision()
            action=b.choose(v)
        # The focal's main/roll phases occur on its own turn. Post-trade
        # participant decisions must not be attributed to a new focal turn.
        own=g.actor==seat and g.phase in ("roll","main") and g.active==seat
        if own:
            if g.turn>start and next_own is None:
                next_own=g.turn
            if action.kind in ("city","settlement"):
                if first is None:
                    first=g.turn
                if action==original and original_first is None:
                    original_first=g.turn
        s.advance(action)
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
    data=[[branch(sim,memo,j,key,seat,a) for j in (a,b)] for key in tapes]
    return {**row,"position":{**entry,"tapes":tapes,
                             "rollouts":[[v[0] for v in pair] for pair in data],
                             "construction":[[v[1] for v in pair] for pair in data]}}


def compact(rows):
    return [{**r,"position":{**r["position"],"x":r["position"]["x"][:len(BASE)]}} for r in rows]


def fit_models(rows):
    models={}
    for k,data,names in (("compact",compact(rows),BASE),("maritime",rows,FEATURES)):
        m=fit(data)
        m.update(threshold=.02,features=names,directions=DIRECTIONS)
        models[k]=m
    return models


def comparisons(rows,models):
    return {k:core.metrics(compact(rows) if k=="compact" else rows,m) for k,m in models.items()}


def ready(metrics):
    c,p=(metrics[k] for k in ("compact","maritime"))
    return passes(p) and all(sum(h["ranked"] for h in p[s]["halves"])>=
        sum(h["ranked"] for h in c[s]["halves"]) for s in ("ordinary","strict"))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seed",type=int,default=33347000)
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
