"""Deterministically couple headline candidates to the champion until an executed move differs."""
from math import exp
from collections import Counter
from planning_winning_offer import policy
from run import Simulation,simulate
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard

AXES={
  "placement":{"snake.forecast":.65,"snake.synergy":1.1,"snake.city":-.90,"snake.floor":1.1,
               "snake.port":.60,"snake.road":.72},
  "development":{"parameters.buy_value":1.05,"parameters.army":1.,"parameters.production":-.52,
                 "parameters.city_resources":.65,"parameters.road_reserve":.88,"cards.plenty":.64},
  "expansion":{"parameters.road_value":1.,"parameters.road_reserve":-1.,"parameters.road_award":.74,
               "parameters.buy_value":-.64,"parameters.diversity":.8,"snake.road":.85},
  "production":{"parameters.production":1.1,"parameters.city_resources":.8,"parameters.diversity":.75,
                "parameters.trade":-.52,"snake.city":.48},
  "commerce":{"parameters.trade":1.2,"parameters.trade_rival":.51,"trade_premium.minimum":-.55,
               "trade_premium.opening":.89,"trade_premium.protection":.76,"counteroffer.risk":.65},
  "denial":{"parameters.robber":1.2,"parameters.army":.45,"parameters.trade_rival":.81,
              "monopoly.denial":.85,"monopoly.surplus":.60,"monopoly.early":-.60}
}
SHAPES={"low":-.42,"high":.42,"focused":.65}
PAIR_COLUMNS=["mode","seed","order","focal","champion_won","steps","first_disagreements"]
BLOCKS=(("mixed",0),("conservative",2000))

def config(base,shape):
    c=dict(base)
    for group in ("parameters","snake","cards","trade_premium","counteroffer","monopoly"):
        c[group]=dict(base[group])
    ceiling={"parameters":8,"snake":4,"cards":8,"trade_premium":5,"counteroffer":5,"monopoly":5}
    for key,x in shape.items():
        group,name=key.split(".")
        c[group][name]=round(min(ceiling[group],base[group][name]*exp(max(-.80,min(.80,x)))),7)
    # Verify true runtime acceptance; no experimental architecture or changes to safety lines.
    for group in ("commit_finish","winning_offer","trade_defense"):
        assert c[group]==base[group]
    policy(1,0,c)
    return c

def population(base):
    return [(f"{name}-{direction}",config(base,{k:factor*x for k,x in vector.items()}))
            for name,vector in AXES.items() for direction,factor in SHAPES.items()]

def executed(a):
    # Action includes all arguments actually interpreted by the engine.
    return [a.kind,a.args]

def divergence(sequence,other):
    return next((i for i,(a,b) in enumerate(zip(sequence,other)) if a!=b),None)

def shadow(item):
    mode,seed,order,focal,candidates,crosscheck=item
    strict=(mode=="conservative")
    lineup=standard.ORDERS[order]
    reference=core._INCUMBENT
    sim=Simulation(seed,core.seats_for(reference,seed,focal,lineup,strict),resource_observers=True)
    g=sim.game
    shadows={name:policy(seed*4+focal,focal,cfg) for name,cfg in candidates}
    first={}
    for step in range(20000):
        if g.winner is not None:break
        b,v=sim.decision()
        a=b.choose(v)
        if v.seat==focal:
            for name,bot in tuple(shadows.items()):
                alt=bot.choose(v)
                if alt!=a:
                    g.validate(alt)
                    first[name]=[step,v.turn,v.phase,executed(a),executed(alt)]
                    del shadows[name]
        offset=len(g.events)
        sim.advance(a)
        if shadows:
            (o,)=g.resource_views(offset,(focal,))
            for bot in shadows.values():
                bot.observe(o)
    else:raise RuntimeError("Unfinished champion shadow game")
    assert "noop" not in first
    if crosscheck:
        for name,cfg in candidates:
            if name not in ("noop","placement-high","development-high","commerce-low"):continue
            actual,seq=simulate(seed,bots=core.seats_for(cfg,seed,focal,lineup,strict),resource_observers=True)
            i=divergence(sim.actions,seq)
            mark=first.get(name)
            if i is None:
                assert len(seq)==len(sim.actions) and actual.winner==g.winner
                assert mark is None
            else:
                assert mark is not None and mark[0]==i
                assert mark[3]==executed(sim.actions[i]) and mark[4]==executed(seq[i])
            assert actual.winner==g.winner or mark is not None
    return [mode,seed,order,focal,g.winner==focal,len(sim.actions),first]

def coverage(rows,n):
    games=len(rows)
    gains=[r for r in rows if not r[4] and n in r[6]]
    losses=[r for r in rows if r[4] and n in r[6]]
    phases=Counter(r[6][n][2] for r in gains+losses)
    return {"games":games,"upside_games":len(gains),"downside_games":len(losses),
            "first_changes":len(gains)+len(losses),"first_phase":dict(phases),
            "max_in_sample_lift":len(gains)/games}

def prefit(pool,a,report,root,count=108):
    if "coverage_rows" in report:return report["shortlist"]
    arms=population(root)
    candidates=[("noop",root)]+arms
    board_count=6 if a.smoke else count
    raw={(r[0],r[1],r[3]):r for r in report.get("coverage_partial",[])}
    jobs=((mode,seed+offset+i,i%6,f,candidates,i<4 and f in (0,2))
          for seed in [a.coverage_seed] for mode,offset in BLOCKS for i in range(board_count) for f in range(4)
          if (mode,seed+offset+i,f) not in raw
          )
    # The fixed board and phase plans are part of the result even if restarted.
    for j,item in enumerate(pool.map(shadow,jobs,chunksize=2),1):
        raw[item[0],item[1],item[3]]=item
        if j%64==0:
            report["coverage_partial"]=list(raw.values());save(a.output,report)
            print("Coupled game traces",len(raw),"/",board_count*8,flush=True)
    report.pop("coverage_partial",None)
    records=[raw[k] for k in sorted(raw)]
    divided={m:[r for r in records if r[0]==m] for m,_ in BLOCKS}
    report["coverage_rows"]=records
    stats={n:{m:coverage(rows,n) for m,rows in divided.items()} for n,_ in candidates}
    report["coverage_stats"]=stats
    assert all(not stats["noop"][m]["first_changes"] for m,_ in BLOCKS)
    chosen=[]
    # Coverage is an eligibility floor, not a predicted win-rate or tuning objective.
    # Retain one bidirectional pair per axis when possible, lowest parameter change first.
    def reasonable(n):
        return (stats[n]["mixed"]["max_in_sample_lift"]>=.015 and
                stats[n]["conservative"]["max_in_sample_lift"]>=.015) or a.smoke
    for axis in AXES:
        both=[f"{axis}-{key}" for key in ("low","high","focused") if reasonable(f"{axis}-{key}")]
        if both:chosen.append(both[0])
        if len(both)>1 and axis in ("development","commerce","placement"):chosen.append(both[1])
    if not chosen:
        raise RuntimeError("All candidates indistinguishable on fresh fit coverage games")
    report.update(shortlist=chosen,coverage_configs=dict(arms),coverage_columns=PAIR_COLUMNS,
                  coupling_full_pairs=64)
    print("Behavior prefit shortlist",chosen,flush=True)
    save(a.output,report)
    return chosen
