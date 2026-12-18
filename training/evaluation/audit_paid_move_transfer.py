"""Verify the exact pinned prior, fresh partitions, and terminal comparisons."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import train_paid_move_transfer as t
from train_planning_v2 import save


def audit(path):
    report=json.loads(path.read_bytes())
    m=report["meta"]
    def get(name,gz=False):
        suffix=f".{name}.json"+(".gz" if gz else "")
        return t.prior.read(path.with_suffix(suffix),report[name+"_sha256"],gz)
    prior=t.prior.read(t.PRIOR_PATH,m["prior_sha256"])["pooled"]
    hist,old=t.prior.corpus(m["simulator_sha256"],m["graph_sha256"])
    if (m["prior_sha256"]!=t.PRIOR_SHA or prior!=t.prior.fit(hist,"pooled")
        or len(hist)!=m["historical_fit_menus"]
        or sha256(Path(t.__file__).read_bytes()).hexdigest()!=m["source_sha256"]):
        raise ValueError("Historical prior not reproduced")
    census=get("census",True)
    sets=[]
    for fold,offset in (("fit",0),("hold",2000)):
        expected={(m["seed"]+offset+i,i%6,s,b)
                  for i in range(m["boards"]) for s in range(4) for b in (False,True)}
        observed=Counter(tuple(q[k] for k in ("seed","order","seat","strict")) for q in census[fold])
        if observed!=dict.fromkeys(expected,1):
            raise ValueError("Board, seat and order census not exact")
        sets.append({a[0] for a in observed})
    if (sets[0]&sets[1] or (old|set(range(37347000,37347084)))&(sets[0]|sets[1])):
        raise ValueError("Fresh or historical board overlap")
    gate,plan=t.schedule(census)
    if gate!=report["gate"] or plan!=get("plan",True) or bool(plan)!=report["labelled"]:
        raise ValueError("Sampling plan differs")
    answer=dict(board_disjoint=True,historical_fit_menus=len(hist),fit_menus=0,
                hold_menus=0,terminal_branches=0)
    if not plan:
        if any(k in report for k in ("fit_sha256","hold_sha256","model_sha256","hold")) or report["diagnostic_pass"]:
            raise ValueError("Ineligible census accessed labels")
        return answer
    seen=set()
    groups={}
    for fold,n in (("fit",t.FIT_TAPES),("hold",t.HOLD_TAPES)):
        groups[fold]=get(fold,True)
        coverage={}
        for label,row in zip(groups[fold],plan[fold],strict=True):
            p=label["position"]
            d=row["direction"]
            grid=coverage.setdefault(d,Counter())
            grid["strict" if row["strict"] else "ordinary"]+=1
            if ({**label,"position":{k:v for k,v in p.items() if k not in ("tapes","outcomes")}}!=row
                or not t.paid(d) or ">".join(x[0] for x in p["actions"])!=d
                or p["tapes"]!=t.keys(row,n) or seen.intersection(p["tapes"])
                or len(p["outcomes"])!=n or any(len(pair)!=2 or any(
                    w not in (0,1) or end<p["turn"] for w,end in pair)
                    for pair in p["outcomes"])):
                raise ValueError("Illegal, unfinished, or unpaired label")
            seen.update(p["tapes"])
        answer[fold+"_menus"]=len(groups[fold])
        answer[fold+"_coverage"]=coverage
    model=get("model")
    if model!=t.fit(groups["fit"],prior):
        raise ValueError("Frozen heads not reproduced from fit only")
    metrics=t.metrics(groups["hold"],model)
    if metrics!=report["hold"] or t.passes(metrics)!=report["diagnostic_pass"]:
        raise ValueError("Held metrics differ")
    answer["terminal_branches"]=2*len(seen)
    return answer


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    save(a.output,audit(a.report))


if __name__=="__main__":
    main()
