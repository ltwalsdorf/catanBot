"""Verify all triple menus and reproduce frozen heads and held decisions."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import train_joint_paid_menus as t
from train_planning_v2 import save


def audit(path):
    r=json.loads(path.read_bytes())
    m=r["meta"]
    def get(k,z=True):
        return t.common.read(path.with_suffix(f".{k}.json"+(".gz" if z else "")),r[k+"_sha256"],z)
    if sha256(Path(t.__file__).read_bytes()).hexdigest()!=m["source_sha256"]:
        raise ValueError("Source mismatch")
    census=get("census")
    for fold,off in (("fit",0),("hold",2000)):
        expected=Counter((m["seed"]+off+i,i%6,s,b) for i in range(m["boards"])
                         for b in (False,True) for s in range(4))
        if expected!=Counter(tuple(row[k] for k in ("seed","order","seat","strict")) for row in census[fold]):
            raise ValueError("Missing exact seat/order coverage")
    support,plan=t.schedule(census)
    if plan!=get("plan") or support!=r["support"]:
        raise ValueError("Plan differs")
    result=dict(board_disjoint=True,fit_menus=0,hold_menus=0,terminal_branches=0)
    if not plan:
        if r["diagnostic_pass"] or "hold" in r or "fit_sha256" in r:
            raise ValueError("Unsupported plan opened outcomes")
        return result
    seen=set()
    sets={}
    for k in ("fit","hold"):
        rows=sets[k]=get(k)
        result[k+"_menus"]=len(rows)
        for row,before in zip(rows,plan[k],strict=True):
            p=row["position"]
            if ({**row,"position":{x:y for x,y in p.items() if x not in ("tapes","outcomes")}}!=before
                or [x[0] for x in p["actions"]]!=row["kinds"] or len(set(row["kinds"]))!=3
                or not all(t.prev.paid(row["kinds"][0]+">"+u) for u in row["kinds"][1:])
                or p["tapes"]!=t.prev.keys(before,t.TAPES[k]) or seen.intersection(p["tapes"])
                or len(p["outcomes"])!=t.TAPES[k]
                or any(len(tr)!=3 or any(w not in (0,1) or end<p["turn"] for w,end in tr) for tr in p["outcomes"])):
                raise ValueError("Malformed, duplicate, or nonterminal label")
            seen.update(p["tapes"])
    model=get("model",False)
    if model!=t.fit(sets["fit"]):
        raise ValueError("Model not reproduced from fit labels")
    hold=t.metrics(sets["hold"],model)
    if hold!=r["hold"] or t.passes(hold)!=r["diagnostic_pass"]:
        raise ValueError("Unreproducible results")
    result["terminal_branches"]=3*len(seen)
    return result


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    save(a.output,audit(a.report))


if __name__=="__main__":
    main()
