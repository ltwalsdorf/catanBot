"""Rank when to decline literal incumbent trade responses using matched outcomes."""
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
from simulator import Action,COSTS,bank_rate,covers
from train_project_menu_rank import min_deficit
import train_coverage_first_rank as core
from train_expert_disagreement import fit,locked,passes,TAPES
from train_planning_v2 import save

DIRECTIONS=("accept>reject","counter>reject")
BASE=("turn","own_score","maker_score","leader_score","own_hand","maker_hand",
      "delta_proposed_receive","delta_proposed_give","delta_proposed_net","delta_breadth",
      "delta_gross","delta_give_ratio","delta_ask_ratio","delta_card_overlap","delta_offer_churn",
      "delta_accept","delta_counter")
EXTRAS=("delta_city_deficit","delta_settlement_deficit","delta_road_deficit","delta_buy_deficit",
        "delta_seven_exposure","delta_own_liquidity","delta_maker_liquidity",
        "delta_red_flags","delta_replacement_cost","delta_rival_replacement",
        "delta_discount_opportunity","delta_buy_recipe","delta_window")
DENIAL=("maker_city_eligible","maker_city_production","maker_city_material_gain",
        "maker_scarce_city_gain","maker_city_gain_x_production","own_city_bank_fallback",
        "own_city_ready","own_city_deficit_change")
FEATURES=BASE+EXTRAS+DENIAL
ZERO=(0,)*5


def terms(v,a):
    if a.kind=="accept":
        return v.offer.take,v.offer.give
    if a.kind=="counter":
        return a.args[1],a.args[2]
    return ZERO,ZERO


def describe(v,a):
    give,take=terms(v,a)
    paid,received=sum(give),sum(take)
    return (received,paid,received-paid,sum(n>0 for n in take),received+paid,paid/max(1,received),
            received/max(1,paid),sum(min(n,k) for n,k in zip(v.offer.give,take,strict=True)),
            int(a.kind=="counter"),int(a.kind=="accept"),int(a.kind=="counter"))


def detailed(v,a,rates):
    give,take=terms(v,a)
    after=tuple(h-g+t for h,g,t in zip(v.hand,give,take,strict=True))
    p,m=v.seat,v.offer.maker
    supply=v.hand_sizes[m]
    return (*(min_deficit(after,COSTS[k]) for k in ("city","settlement","road","buy")),
            int(sum(after)>7),sum(after)/(1+sum(rates[p])),
            (supply+sum(give)-sum(take))/(1+sum(rates[m])),
            int(sum(take)>supply),
            sum((t-g)/(0.10+q) for g,t,q in zip(give,take,rates[p],strict=True))/10,
            sum((g-t)/(0.10+q) for g,t,q in zip(give,take,rates[m],strict=True))/10,
            sum((t-g)*(4-bank_rate(v.board.ports,v.buildings,p,j)) for j,(g,t) in enumerate(zip(give,take,strict=True))),
            int(covers(after,COSTS["buy"])),
            int(covers(after,COSTS["city"]) or covers(after,COSTS["settlement"])))


def city_open(v,seat):
    owned=[b[1] for b in v.buildings if b and b[0]==seat]
    return int(1 in owned and owned.count(2)<4)


def city_bank_fallback(v):
    """Exact one-exchange city funding from visible cards/bank/port."""
    recipe=COSTS["city"]
    if not city_open(v,v.seat) or min_deficit(v.hand,recipe)!=1:
        return 0
    missing=next(i for i,n in enumerate(recipe) if v.hand[i]<n)
    if not v.bank[missing]:
        return 0
    return int(any(i!=missing and v.hand[i]-recipe[i]>=bank_rate(v.board.ports,v.buildings,v.seat,i)
                   for i in range(5)))


def denial(v,a,rates):
    give,take=terms(v,a)
    maker=v.offer.maker
    legal=city_open(v,maker)
    wheat,ore=(rates[maker][i] for i in (3,4))
    gain=sum(give[i]-take[i] for i in (3,4))
    scarce=sum((give[i]-take[i])/(.1+rates[maker][i]) for i in (3,4))/10
    production=(wheat+ore)*legal
    after=tuple(h-g+t for h,g,t in zip(v.hand,give,take,strict=True))
    return (legal,production,gain,scarce,gain*production,city_bank_fallback(v),
            int(city_open(v,v.seat) and covers(v.hand,COSTS["city"])),
            min_deficit(after,COSTS["city"])-min_deficit(v.hand,COSTS["city"]))


def realize(bot,v,a,seen,step):
    if (v.phase!="main" or v.offer is None or v.offer.target!=v.seat or max(v.scores)>=9
        or a.kind not in ("accept","counter") or (a.kind=="accept" and Action("accept") not in v.actions)
        or Action("reject") not in v.actions):
        return {}
    b=Action("reject")
    direction=a.kind+">"+b.kind
    if direction in seen:
        return {}
    if a.kind=="counter":
        if (Action("counter") not in v.actions or len(a.args)!=3
            or a.args[0]!=v.offer.maker or not covers(v.hand,a.args[1])):
            return {}
    p,m=v.seat,v.offer.maker
    rates=production(v.board,v.buildings,v.robber)
    head=[v.turn/100,v.scores[p]/10,v.scores[m]/10,max(v.scores)/10,v.hand_sizes[p]/12,v.hand_sizes[m]/12]
    left,right=describe(v,a),describe(v,b)
    rich_l,rich_r=detailed(v,a,rates),detailed(v,b,rates)
    # Convert nested simulator tuples into replay-stable JSON lists.
    actions=json.loads(json.dumps([core.packed(x) for x in (a,b)]))
    incoming=json.loads(json.dumps([m,p,v.offer.give,v.offer.take]))
    return {direction:dict(step=step,turn=v.turn,actions=actions,offer=incoming,
                x=[*head,*(y-x for x,y in zip(left,right,strict=True)),
                   *(y-x for x,y in zip(rich_l,rich_r,strict=True)),*denial(v,a,rates)])}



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


# Measure economic variation, not card counts: accepted offers are often
# one-for-one, but a one-for-one involving scarce ore is not exchangeable
# with a one-for-one involving abundant brick.
GATE_FEATURES=("delta_city_deficit","delta_settlement_deficit","delta_buy_deficit",
               "delta_own_liquidity","delta_maker_liquidity","delta_replacement_cost",
               "delta_rival_replacement","maker_city_material_gain","maker_scarce_city_gain",
               "own_city_bank_fallback","own_city_deficit_change")


def gate(census):
    if len(GATE_FEATURES)!=len(range(core.EXPLICIT.start,core.EXPLICIT.stop)):
        raise ValueError("Unexpected coverage schema")
    indices=[FEATURES.index(k) for k in GATE_FEATURES]
    projected={}
    original={}
    for fold,rows in census.items():
        projected[fold]=[]
        for r in rows:
            kept={}
            for d,p in r["menus"].items():
                key=(r["seed"],r["seat"],r["strict"],d)
                original[key]=p
                x=p["x"].copy()
                x[core.EXPLICIT]=[x[i] for i in indices]
                kept[d]={**p,"x":x}
            projected[fold].append({**r,"menus":kept})
    audit,selected=core.schedule(projected)
    audit.update(preassigned=list(DIRECTIONS),variation_features=list(GATE_FEATURES))
    if set(audit["directions"])!=set(DIRECTIONS):
        return audit,{}
    return audit,{fold:[{**r,"position":original[(r["seed"],r["seat"],r["strict"],r["direction"])]}
                        for r in rows] for fold,rows in selected.items()}


def branch(sim,memo,action,key,seat):
    s=deepcopy(sim,dict(memo))
    s.game.dice=dice(key ^ 0x317991)
    sampled_future(s.game,key ^ 0x317DE08)
    g=s.game
    maker=g.offer.maker
    end_turn=g.turn+4
    # Closure of the original negotiation, then actual paid construction
    # for both participants over the next four global turn numbers.
    costs=[[0,0,0,0],[0,0,0,0]]
    kinds=("city","settlement","road","buy")
    unresolved=True
    closed=0
    offset=len(g.events)
    s.advance(action)
    for _ in range(20000):
        for e in g.events[offset:]:
            if unresolved and e.kind=="trade" and seat in (e.data[0].target,e.data[0].maker):
                closed=1
            if g.turn>=end_turn or e.kind not in ("buy","build") or not sum(e.data[-1]):
                continue
            if e.data[0] in (seat,maker):
                costs[(seat,maker).index(e.data[0])][kinds.index("buy" if e.kind=="buy" else e.data[1])]+=1
        unresolved=unresolved and g.offer is not None
        if g.winner is not None:
            return [int(g.winner==seat),g.turn],closed,costs
        offset=len(g.events)
        bot,v=s.decision()
        s.advance(bot.choose(v))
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
    b=next(j for j in v.actions if json.loads(json.dumps(core.packed(j)))==entry["actions"][1])
    memo={id(m):m for bot0 in sim.bots if (m:=getattr(getattr(bot0,"bot",bot0),"model",None)) is not None}
    start=((seed*4+seat)*20000+step)*16
    tapes=list(range(start,start+TAPES))
    sim.game.validate(a)
    sim.game.validate(b)
    data=[[branch(sim,memo,j,key,seat) for j in (a,b)] for key in tapes]
    return {**row,"position":{**entry,"tapes":tapes,
                             "rollouts":[[v[0] for v in pair] for pair in data],
                             "trade_closed":[[v[1] for v in pair] for pair in data],
                             "paid_construction":[[v[2] for v in pair] for pair in data]}}


def compact(rows):
    return [{**r,"position":{**r["position"],"x":r["position"]["x"][:len(BASE)]}} for r in rows]


def fit_models(rows):
    models={}
    for k,data,names in (("compact",compact(rows),BASE),("context",rows,FEATURES)):
        m=fit(data)
        m.update(threshold=.02,features=names,directions=DIRECTIONS)
        models[k]=m
    return models


def comparisons(rows,models):
    return {k:core.metrics(compact(rows) if k=="compact" else rows,m) for k,m in models.items()}


def ready(metrics):
    c,p=(metrics[k] for k in ("compact","context"))
    return passes(p) and all(sum(h["ranked"] for h in p[s]["halves"])>=
        sum(h["ranked"] for h in c[s]["halves"]) for s in ("ordinary","strict"))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seed",type=int,default=33647000)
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
