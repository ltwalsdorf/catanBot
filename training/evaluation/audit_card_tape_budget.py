"""Verify equal tape budgets, nested observations, and held replay metrics."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import train_card_tape_budget as t
from audit_mature_card_opportunity import repeatability
from train_planning_v2 import save


def audit(path):
    r=json.loads(path.read_bytes())
    m=r["meta"]
    for f,k in ((t,"source"),(t.t,"mature_source")):
        if sha256(Path(f.__file__).read_bytes()).hexdigest()!=m[k+"_sha256"]:
            raise ValueError("Source pin mismatch")
    def get(k,z=True):
        return t.t.p.prior.read(path.with_suffix(f".{k}.json"+(".gz" if z else "")),r[k+"_sha256"],z)
    census=get("census")
    for f,off in (("fit",0),("hold",2000)):
        expected=Counter((m["seed"]+off+i,i%6,s,b) for i in range(m["boards"]) for s in range(4) for b in (False,True))
        if expected!=Counter(tuple(q[k] for k in ("seed","order","seat","strict")) for q in census[f]):
            raise ValueError("Bad rotated board census")
    plan=t.schedule(census)
    if plan!=get("plan"):
        raise ValueError("Coverage plan differs")
    if not plan:
        if r["diagnostic_pass"] or "fit_sha256" in r:
            raise ValueError("Ineligible plan received outcomes")
        return dict(board_disjoint=True,terminal_branches=0)
    seen=set()
    labels={}
    for f in ("fit","hold"):
        labels[f]=get(f)
        for row,base in zip(labels[f],plan[f],strict=True):
            q=row["position"]
            n=t.HELD if f=="hold" else t.DEEP if row["deep"] else t.THIN
            if ({**row,"position":{k:v for k,v in q.items() if k not in ("tapes","outcomes")}}!=base
                or q["tapes"]!=t.t.p.keys(base,n) or seen.intersection(q["tapes"]) or len(q["outcomes"])!=n
                or any(len(pair)!=2 or any(w not in (0,1) or end<q["turn"] for w,end in pair)
                       for pair in q["outcomes"])):
                raise ValueError("Invalid label")
            seen.update(q["tapes"])
    views=t.views(labels["fit"])
    budgets={k:sum(len(r["position"]["tapes"]) for r in b) for k,b in views.items()}
    if budgets!=r["fit_tapes"] or budgets["breadth"]!=budgets["depth"]:
        raise ValueError("Fit compute not matched")
    heads=get("model",False)
    if heads!=t.fit(labels["fit"]):
        raise ValueError("Fit-only reproducibility lost")
    held=t.metrics(labels["hold"],heads)
    if (held!=r["hold"] or [k for k in ("breadth","depth") if t.passes(held,k)]!=r["diagnostic_pass"]):
        raise ValueError("Held stats mismatch")
    return dict(board_disjoint=True,terminal_branches=2*len(seen),budgets=budgets,
                board_counts={k:len({r["seed"] for r in v}) for k,v in views.items()},
                opposite_half_diagnostic={k:repeatability(v) for k,v in (views|{"held":labels["hold"]}).items()})


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    save(a.output,audit(a.report))


if __name__=="__main__":
    main()
