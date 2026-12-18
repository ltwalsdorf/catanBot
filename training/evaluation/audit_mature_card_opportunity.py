"""Reproduce eligibility, matched terminal labels, and the frozen held test."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import train_mature_card_opportunity as t
from train_planning_v2 import save


def repeatability(rows):
    result={}
    for strict in (False,True):
        for d in t.DIRS:
            group=[r for r in rows if r["strict"]==strict and r["position"]["key"]==d]
            diag=Counter(menus=len(group),boards=len({r["seed"] for r in group}),both_positive=0,
                         opposite_signs=0,same_half_gain=0,opposite_half_gain=0)
            for row in group:
                data=row["position"]["outcomes"]
                n=len(data)//2
                effects=[sum(b[0]-a[0] for a,b in subset) for subset in (data[:n],data[n:])]
                a,b=effects
                diag.update(both_positive=a>0 and b>0,opposite_signs=a*b<0,
                            same_half_gain=max(0,a)+max(0,b),
                            opposite_half_gain=(b if a>0 else 0)+(a if b>0 else 0))
            result[d+"/"+str(strict)]=diag
    return result


def audit(path):
    r=json.loads(path.read_bytes())
    m=r["meta"]
    if sha256(Path(t.__file__).read_bytes()).hexdigest()!=m["source_sha256"]:
        raise ValueError("Source differs")
    def get(k,z=True):
        return t.p.prior.read(path.with_suffix(f".{k}.json"+(".gz" if z else "")),r[k+"_sha256"],z)
    census=get("census")
    stats=dict(board_disjoint=True,fit_menus=0,hold_menus=0,terminal_branches=0)
    for f,off in (("fit",0),("hold",2000)):
        expect=Counter((m["seed"]+off+i,i%6,s,b) for i in range(m["boards"]) for s in range(4) for b in (False,True))
        if expect!=Counter(tuple(x[k] for k in ("seed","order","seat","strict")) for x in census[f]):
            raise ValueError("Incorrect rotated census")
    coverage,plan=t.schedule(census)
    if coverage!=r["coverage"] or plan!=get("plan"):
        raise ValueError("Outcome-free selection not reproduced")
    if not plan:
        if r["diagnostic_pass"] or "fit_sha256" in r:
            raise ValueError("Ineligible plan opened labels")
        return stats
    seen=set()
    groups={}
    for fold,n in t.TAPES.items():
        groups[fold]=get(fold)
        stats[fold+"_menus"]=len(groups[fold])
        for row,base in zip(groups[fold],plan[fold],strict=True):
            q=row["position"]
            a,b=(z[0] for z in q["actions"])
            if ({**row,"position":{k:v for k,v in q.items() if k not in ("outcomes","tapes")}}!=base
                or not ((a in t.DEV and b in t.PAID and q["card"]==a and q["key"]==t.DIRS[0])
                        or (b in t.DEV and a in t.PAID and q["card"]==b and q["key"]==t.DIRS[1]))
                or q["tapes"]!=t.p.keys(row,n) or seen.intersection(q["tapes"])
                or len(q["outcomes"])!=n or any(len(pair)!=2 or any(w not in (0,1) or end<q["turn"]
                    for w,end in pair) for pair in q["outcomes"])):
                raise ValueError("Incorrect mature-card outcomes")
            seen.update(q["tapes"])
    model=get("model",False)
    if model!=t.fit(groups["fit"]):
        raise ValueError("Unable to reproduce fit-only model")
    hold=t.metrics(groups["hold"],model)
    if hold!=r["hold"] or t.passes(hold)!=r["diagnostic_pass"]:
        raise ValueError("Mismatch in held results")
    stats["terminal_branches"]=2*len(seen)
    stats["opposite_half_diagnostic"]={k:repeatability(v) for k,v in groups.items()}
    return stats


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    save(a.output,audit(a.report))


if __name__=="__main__":
    main()
