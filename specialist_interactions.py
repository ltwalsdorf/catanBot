"""Conservative factorial search over draft, development and negotiation modules."""
from copy import deepcopy
from itertools import combinations
from hashlib import sha256
import json
from math import isfinite
from planning_winning_offer import policy

# Keep ordinary score weights and deterministic win search byte-identical.
MODULES={
 "draft-wide":{"snake":{"forecast":1.66,"synergy":.72,"road":.18,"city":1.28,"port":.43}},
 "draft-engine":{"snake":{"forecast":1.42,"synergy":.60,"road":.08,"city":2.10,"port":.24}},
 "draft-local":{"snake":{"forecast":.91,"synergy":.78,"road":.26,"city":1.37,"floor":.12}},
 "dev-patient":{"cards":{"plenty":1.92,"knight":.27},
                "monopoly":{"conversion":1.72,"denial":1.07,"patience":4.64,"early":1.18}},
 "dev-tempo":{"cards":{"plenty":1.02,"knight":.09},
               "monopoly":{"conversion":1.69,"denial":.82,"patience":3.18,"early":1.88}},
 "dev-denial":{"cards":{"plenty":1.39,"knight":.38},
                "monopoly":{"conversion":1.33,"denial":1.18,"surplus":.19,"patience":4.24}},
 "market-target":{"counteroffer":{"counter":2.19,"risk":.45,"urgency":.14},
                  "trade_premium":{"minimum":1.19,"premium":.45,"opening":1.81,"protection":1.83}},
 "market-selective":{"counteroffer":{"counter":1.83,"risk":.54,"urgency":.20},
                     "trade_premium":{"minimum":1.42,"premium":.28,"opening":1.62,"scarcity":1.04,"protection":1.94},
                     "trade_defense":{"opponent":.56,"reserve":.18}},
 "market-early":{"counteroffer":{"counter":2.21,"risk":.38,"urgency":.13},
                 "trade_premium":{"minimum":.99,"premium":.46,"opening":2.57,"scarcity":1.08,"protection":1.71},
                 "trade_defense":{"opponent":.35,"reserve":.11}},
}
REGIMES=("mixed","strict","mirror")
FIXED=("architecture","parameters","commit_finish","winning_offer")

def fingerprint(c):
    return sha256(json.dumps(c,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def build(c,ids):
    result=deepcopy(c)
    used=set()
    for name in ids:
        for k,v in MODULES[name].items():
            if k in used:raise ValueError("Cannot mix two experts for the same module")
            used.add(k)
            if k in FIXED or set(v)-set(c[k]) or any(not isfinite(x) for x in v.values()):
                raise ValueError("Cannot edit a protected or unknown policy setting")
            result[k].update(v)
    assert all(result[k]==c[k] for k in FIXED)
    policy(0,0,result)  # Validate the actual first-party policy factory.
    return result

def calc(panel,name):
    new=panel[name];old=panel["incumbent"]
    assert [r[0] for r in new]==[r[0] for r in old] and all(r[2]==4 for r in (*new,*old))
    assert all(len(r)==5 for r in (*new,*old))
    n=sum(r[2] for r in old)
    values=[(a[1]-b[1])/4 for a,b in zip(new,old)]
    gain=sum(values)/len(values)
    vp=(sum(r[4] for r in new)-sum(r[4] for r in old))/n
    assert abs(gain-(sum(r[1] for r in new)-sum(r[1] for r in old))/n)<1e-12
    return {"gain":gain,"vp":vp,"wins":sum(r[1] for r in new),"control_wins":sum(r[1] for r in old),
            "games":n,"unfinished":sum(r[3] for r in (*new,*old))}

def ranks(panels,names,selection=False):
    out={}
    for name in names:
        row={t:calc(panels[t],name) for t in REGIMES}
        m,c,r=(row[t]["gain"] for t in REGIMES)
        main=.60*m+.20*c+.20*r
        downside=.25*min(0.,m,c,r)
        vp=sum(q*row[t]["vp"] for q,t in zip((.60,.20,.20),REGIMES))
        row["fitness"]=main+downside+.008*vp
        row["eligible"]=not any(row[t]["unfinished"] for t in REGIMES) and (not selection or (
            m>=.012 and main>=.013 and min(c,r)>=-.025 and row["fitness"]>=.012))
        out[name]=row
    return out

def finalists(c,order):
    groups={key:[x for x in order if x.startswith(key+"-")] for key in ("draft","dev","market")}
    direct=[[x] for x in order[:3]]
    for a,b in combinations(groups,2):
        direct.append([groups[a][0],groups[b][0]])
    direct.append([q[0] for q in groups.values()])
    return [("+".join(x),build(c,x)) for x in direct]
