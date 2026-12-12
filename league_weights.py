"""Two generations of static planning weight adaptation over related lineups."""
from math import exp,log,sqrt
from random import Random
from planning_winning_offer import parameters,read_snake,read_premium,read_counter,read_defense,read_cards
from train_planning_v2 import paired,scores

FITTING_SEED=850281
WIN_WEIGHTS={"mixed":.48,"premium":.26,"defense":.26}
AXES={
    "growth":{"parameters.production":1.,"parameters.diversity":.75,"parameters.city_resources":.7,
              "snake.synergy":.73,"snake.city":.65,"snake.floor":.55},
    "routes":{"parameters.road_value":1.,"parameters.road_reserve":-.8,"parameters.road_award":.55,"snake.road":.7},
    "cards-and-pressure":{"parameters.buy_value":1.,"parameters.army":.70,"parameters.robber":.67,"cards.knight":.42},
    "bargaining":{"parameters.trade":.73,"parameters.trade_rival":.7,"trade_premium.premium":.85,
                  "trade_premium.opening":-1.,"trade_premium.minimum":.72,"trade_premium.protection":.7,
                  "counteroffer.risk":1.,"trade_defense.loss":.82}
}
KEYS=tuple(sorted({k for axis in AXES.values() for k in axis}))
LIMIT=.56

def get(c,k):
    a,b=k.split(".")
    return c[a][b]

def make(base, shifts):
    cfg=dict(base)
    for block in ("parameters","snake","cards","trade_premium","counteroffer","trade_defense"):
        cfg[block]=dict(base[block])
    for k in KEYS:
        a,b=k.split(".")
        gain=max(-LIMIT,min(LIMIT,shifts.get(k,0.)))
        upper={"parameters":8,"snake":4,"cards":8,"trade_premium":5,"counteroffer":5,"trade_defense":15}[a]
        cfg[a][b]=round(min(upper,get(base,k)*exp(gain)),7)
    assert cfg["commit_finish"]==base["commit_finish"] and cfg["winning_offer"]==base["winning_offer"]
    for block,validate in (("parameters",parameters),("snake",read_snake),("cards",read_cards),
                            ("trade_premium",read_premium),("counteroffer",read_counter),
                            ("trade_defense",read_defense)):
        validate(cfg[block])
    return cfg

def delta(cfg,base):
    return {k:log(get(cfg,k)/get(base,k)) for k in KEYS}

def initial(base):
    return [(f"{name}-{sign:+d}",make(base,{k:sign*.39*x for k,x in axis.items()}))
            for name,axis in AXES.items() for sign in (-1,1)]

def resample(base,order):
    rng=Random(FITTING_SEED)
    ranks=(4,3,2,1)
    elites=[delta(c,base) for _,c in order[:4]]
    center={k:sum(w*d[k] for w,d in zip(ranks,elites))/sum(ranks) for k in KEYS}
    out=order[:2]+[("center",make(base,center))]
    for j in range(2):
        eps={k:rng.gauss(0,.21) for k in KEYS}
        out.extend((f"mirror-{j}-{s:+d}",make(base,{k:center[k]+s*eps[k] for k in KEYS}))
            for s in (-1,1))
    # Recombine the strongest trading and strongest non-trading axes separately.
    a,b=elites[:2]
    merged={k:(b[k] if k in AXES["bargaining"] else a[k]) for k in KEYS}
    out.append(("portfolio-crossover",make(base,merged)))
    return out,{"elite":[n for n,_ in order[:4]],"log_center":center,"perturbation_sigma":.21}

def compare(pop,panels,base):
    report={}
    for name,config in pop:
        metrics={r:paired(rows[name],rows["incumbent"]) for r,rows in panels.items()}
        gains={r:p["gain"] for r,p in metrics.items()}
        rms=sqrt(sum(x*x for x in delta(config,base).values())/len(KEYS))
        least=min(gains.values())
        value=sum(WIN_WEIGHTS[k]*p for k,p in gains.items())+.36*min(0.,least)-.007*rms
        eligible=least>=-.09 and not any(scores(rows[n])["unfinished"]
                 for rows in panels.values() for n in (name,"incumbent"))
        report[name]={**metrics,"fitness":value,"eligible":eligible,"rms_log_weight_change":rms}
    return report
