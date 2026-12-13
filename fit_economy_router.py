"""Measure full-game specialist effects by the same observed start and focal seat."""
from collections import defaultdict
from math import sqrt
from planning_economy_router import ARCH,ROLES,policy,configure,profile,EconomyRouterBot
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard
core.policy=policy

TEMPLATES={
    "build":{"production":1.25,"city_resources":1.45,"road_reserve":1.42,"buy_value":.78,"trade":.93},
    "breadth":{"diversity":1.51,"city_resources":.85,"road_value":1.24,"road_reserve":.80,"trade":1.21},
    "development":{"production":.83,"city_resources":1.28,"buy_value":1.24,"army":1.52,"road_reserve":.75},
    "trade":{"production":.91,"diversity":.85,"trade":1.49,"trade_rival":1.56,"road_reserve":.80,"buy_value":.91},
    "routes":{"road_value":1.44,"road_reserve":.72,"road_award":1.37,"buy_value":.82,"army":.91}
}
FIT_MODES=("ordinary","conservative","mirror")
MODE_SUMS={"ordinary":.56,"conservative":.27,"mirror":.17}

def prototypes(base):
    return {n:{k:round(x*t.get(k,1),7) for k,x in base["parameters"].items()} for n,t in TEMPLATES.items()}

def checkpoint(base,experts,mapping,stop=11):
    used={k:v for k,v in experts.items() if k in mapping.values()}
    c={"variants":used,"mapping":mapping,"stop_at":stop}
    configure(c)
    return {**base,"architecture":ARCH,"economy_router":c}

def one(item):
    i,seed,focal,mode,name,cfg=item
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[i%6]
    s=Simulation(seed,core.seats_for(cfg,seed,focal,lineup,mode=="conservative"),resource_observers=True)
    g=s.game
    role=None
    for _ in range(20000):
        if g.winner is not None:
            assert role is not None
            bot=s.bots[focal]
            if isinstance(bot,EconomyRouterBot):
                assert bot.start_role==role
            return [mode,seed,focal,name,role,int(g.winner==focal),g.score(focal,True)]
        b,v=s.decision()
        if role is None and v.seat==focal and not v.phase.startswith("setup"):role=profile(v)
        s.advance(b.choose(v))
    raise RuntimeError("Unfinished specialist warmup")

def fit(pool,a,report):
    base=report["incumbent_config"]
    experts=prototypes(base)
    options=[("base",base)]+[(n,checkpoint(base,experts,{r:n for r in ROLES})) for n in experts]
    raw={(r[0],r[1],r[2],r[3]):r for r in report.get("rollout_samples",[])}
    blocks={m:a.seed+3000*j for j,m in enumerate(FIT_MODES)}
    jobs=((i,blocks[m]+i,f,m,n,c) for m in FIT_MODES for i in range(a.rollout_boards)
          for f in range(4) for n,c in options if (m,blocks[m]+i,f,n) not in raw)
    for i,r in enumerate(pool.map(one,jobs,chunksize=4),1):
        raw[tuple(r[:4])]=r
        if i%192==0:
            report["rollout_samples"]=list(raw.values());save(a.output,report)
            print("matched specialist games",len(raw),"/",len(FIT_MODES)*len(options)*4*a.rollout_boards,flush=True)
    report["rollout_samples"]=[raw[k] for k in sorted(raw)]
    counts=defaultdict(lambda:defaultdict(list))
    for (m,s,f,n),r in raw.items():
        if n=="base":continue
        anchor=raw[m,s,f,"base"]
        if r[4]!=anchor[4]:
            raise ValueError("An expert changed the starting position; paired strata invalid")
        counts[r[4],n][m].append(r[5]-anchor[5])
        counts["all",n][m].append(r[5]-anchor[5])
    stats={}
    for group in (*ROLES,"all"):
        stats[group]={}
        for n in experts:
            data=counts[group,n]
            metrics={m:{"n":len(data[m]),"lift":sum(data[m])/len(data[m]) if data[m] else 0.,
                        "flips":sum(bool(x) for x in data[m])} for m in FIT_MODES}
            mean=sum(MODE_SUMS[m]*v["lift"] for m,v in metrics.items())
            worst=min(v["lift"] for v in metrics.values())
            count=sum(v["n"] for v in metrics.values())
            variance=sum(MODE_SUMS[m]**2*sum(x*x for x in data[m])/max(1,len(data[m]))**2 for m in FIT_MODES)
            stats[group][n]={"metrics":metrics,"fit_gain":mean,"worst":worst,"n":count,
                             "risk_adjusted":mean+.30*min(0.,worst)-.46*sqrt(variance)}
    best=max(experts,key=lambda n:stats["all"][n]["risk_adjusted"])
    def route(floor,worst_floor,metric):
        result={}
        for r in ROLES:
            opts=[(v[metric],n) for n,v in stats[r].items() if v["n"]>=36 and v["worst"]>=worst_floor
                  and min(x["n"] for x in v["metrics"].values())>=8]
            val,name=max(opts,default=(0.,"base"))
            result[r]=name if val>floor else "base"
        return result
    broad=route(.004,-.13,"fit_gain")
    safe=route(.001,-.09,"risk_adjusted")
    # All-Base fit lanes are valid diagnostics but do not create real releases.
    plans={
      "route-wide":checkpoint(base,experts,broad),
      "route-early":checkpoint(base,experts,broad,8),
      "route-safe":checkpoint(base,experts,safe),
      "route-safe-early":checkpoint(base,experts,safe,8),
      "static-best":checkpoint(base,experts,{r:best for r in ROLES})
    }
    report["fit_diagnostics"]={"fit_blocks":blocks,"fit_modes":list(FIT_MODES),"weights":MODE_SUMS,
         "specialists":experts,"same_start_and_focal_seat":True,"role_effects":stats,"fit_plans":plans}
    report["learned_weights"]=plans
    print("Specialist roles",broad,safe,"static best",best,flush=True)
    save(a.output,report)
    return plans
