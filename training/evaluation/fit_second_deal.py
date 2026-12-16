"""Measure dormant quote opportunities without changing the incumbent's actions."""
from pathlib import Path
from planning_second_deal import ARCH,KEYS
from run import simulate
import train_discard_horizon as runner
import validate_strong as standard

def probe(job):
    seed,i,focal,strict=job
    cfg={**runner._INCUMBENT,"architecture":ARCH,"second_deal":dict(zip(KEYS,(.08,.055,2,True,False,True)))}
    bots=runner.seats_for(cfg,seed,focal,standard.ORDERS[i%6],strict)
    game,_=simulate(seed,bots=bots,resource_observers=True)
    f=bots[focal]
    return [seed,i,focal,strict,game.winner,f.second_end_checks,f.opportunities]

def support(pool,report,save,out,schedule):
    key="support_raw"
    if key in report:return report[key]
    jobs=[(seed+i,i,f,strict) for seed,n,strict in schedule.values() for i in range(n) for f in range(4)]
    raw=report.pop("support_partial",[]);have={(r[0],r[2]) for r in raw}
    for j,r in enumerate(pool.map(probe,(t for t in jobs if (t[0],t[2]) not in have),chunksize=2),1):
        raw.append(r)
        if j%90==0:
            print("support games",len(raw),"of",len(jobs),flush=True)
            save(out,{**report,"support_partial":raw})
    raw.sort(key=lambda x:(x[0],x[2]))
    report[key]=raw
    d={}
    for name,strict in (("mixed",False),("strict",True)):
        group=[r for r in raw if r[3]==strict]
        opp=[q for r in group for q in r[6]]
        d[name]={"games":len(group),"checked":sum(r[5] for r in group),
                 "unfinished":sum(r[4] is None for r in group),
                 "with_opportunity":sum(bool(r[6]) for r in group),
                 "quotes":len(opp),"certified":sum(q[1]=="finish" for q in opp),
                 "construction":sum(q[1]=="build" for q in opp)}
    report["support"]=d
    save(out,report);print("Measured support",d,flush=True)
    return raw
