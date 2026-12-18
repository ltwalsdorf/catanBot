"""Verify fit sign support, frozen hurdle heads and calibrated held outcomes."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import train_paired_outcome_hurdle as t
from audit_mature_card_opportunity import repeatability
from train_planning_v2 import save


def audit(path):
    r=json.loads(path.read_bytes())
    m=r["meta"]
    for mod,k in ((t,"source"),(t.design,"design_source"),(t.t,"mature_source")):
        if sha256(Path(mod.__file__).read_bytes()).hexdigest()!=m[k+"_sha256"]:
            raise ValueError("Changed source")
    def get(k,z=True):
        return t.t.p.prior.read(path.with_suffix(f".{k}.json"+(".gz" if z else "")),r[k+"_sha256"],z)
    census=get("census")
    for fold,off in (("fit",0),("hold",2000)):
        expected=Counter((m["seed"]+i+off,i%6,s,b) for i in range(m["boards"])
                         for s in range(4) for b in (False,True))
        if expected!=Counter(tuple(q[k] for k in ("seed","order","seat","strict")) for q in census[fold]):
            raise ValueError("Incorrect board disjointness or seat/order rotation")
    plan=t.design.schedule(census)
    if plan!=get("plan"):
        raise ValueError("Changed outcome-free selection")
    result=dict(board_disjoint=True,terminal_branches=0,held_labelled=False)
    if not plan:
        if "fit_sha256" in r or r["diagnostic_pass"]:
            raise ValueError("Ineligible plan")
        return result
    seen=set()
    def labelled(k):
        data=get(k)
        n=t.TAPES[k]
        for row,expected in zip(data,plan[k],strict=True):
            q=row["position"]
            if ({**row,"position":{i:j for i,j in q.items() if i not in ("tapes","outcomes")}}!=expected
                or q["tapes"]!=t.t.p.keys(row,n) or seen.intersection(q["tapes"]) or len(q["outcomes"])!=n
                or any(len(pair)!=2 or any(w not in (0,1) or end<q["turn"] for w,end in pair)
                       for pair in q["outcomes"])):
                raise ValueError("Invalid terminal label")
            seen.update(q["tapes"])
        return data
    fit=labelled("fit")
    g=t.support(fit)
    if g!=r["fit_sign_support"]:
        raise ValueError("Fit support mismatch")
    result.update(fit_menus=len(fit),fit_sign_support=g,terminal_branches=2*len(seen))
    if not t.sufficient(g):
        if any(k in r for k in ("hold_sha256","model_sha256")) or r["diagnostic_pass"]:
            raise ValueError("Insufficient fit sign support")
        return result
    model=get("model",False)
    if model!=t.fit(fit):
        raise ValueError("Model not reproducible from fit only")
    held=labelled("hold")
    metrics=t.metrics(held,model)
    if metrics!=r["hold"] or t.passes(metrics)!=r["diagnostic_pass"]:
        raise ValueError("Held aggregates differ")
    result.update(held_labelled=True,held_menus=len(held),terminal_branches=2*len(seen),
                  held_sign_support=t.support(held),opposite_half_diagnostic={
                      "fit":repeatability(fit),"hold":repeatability(held)})
    return result


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    save(a.output,audit(a.report))


if __name__=="__main__":
    main()
