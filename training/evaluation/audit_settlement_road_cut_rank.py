"""Audit same-cost settlement menus, fit-only heads, and grading on unplayed boards."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import train_settlement_road_cut_rank as t
from train_planning_v2 import save


def diagnostics(rows):
    out={}
    for q in rows:
        p=q["position"]
        g=out.setdefault(p["key"]+"/"+str(q["strict"]),Counter())
        g["menus"]+=1
        g["award_removed"]+=p["key"]=="award"
        g["anchor_cut"]+=p["direction"]=="cut>plain"
        signs=[b[0]-a[0] for a,b in p["outcomes"]]
        for x in signs:
            g[str(x)]+=1
        mid=len(signs)//2
        a,b=sum(signs[:mid]),sum(signs[mid:])
        g["both_positive"]+=a>0 and b>0
        g["same_half_gain"]+=max(0,a)+max(0,b)
        g["opposite_half_gain"]+=(b if a>0 else 0)+(a if b>0 else 0)
    return out


def audit(path):
    r=json.loads(path.read_bytes())
    m=r["meta"]
    for module,key in ((t,"source"),(t.learner,"learner")):
        if sha256(Path(module.__file__).read_bytes()).hexdigest()!=m[key+"_sha256"]:
            raise ValueError("Source pin mismatch")
    def get(k,z=True):
        return t.p.prior.read(path.with_suffix(f".{k}.json"+(".gz" if z else "")),r[k+"_sha256"],z)
    raw=get("census")
    for f,off in (("fit",0),("hold",2000)):
        expected=Counter((m["seed"]+i+off,i%6,s,b) for i in range(m["boards"])
                         for s in range(4) for b in (False,True))
        if expected!=Counter(tuple(q[k] for k in ("seed","order","seat","strict")) for q in raw[f]):
            raise ValueError("Incorrect board/seat/order/lineup census")
    counts,plan=t.schedule(raw)
    if counts!=r["coverage"] or plan!=get("plan"):
        raise ValueError("Outcome-free plan differs")
    result=dict(board_disjoint=True,fit_menus=0,held_menus=0,terminal_branches=0)
    if not plan:
        if "fit_sha256" in r or r["diagnostic_pass"]:
            raise ValueError("Unsupported labels were opened")
        return result
    rows={}
    seen=set()
    for f,n in t.TAPES.items():
        rows[f]=get(f)
        for a,b in zip(rows[f],plan[f],strict=True):
            q=a["position"]
            moves=q["actions"]
            exact=q["key"]=="award"
            loss=q["loss"][q["cut_seat"]]
            if ({**a,"position":{k:v for k,v in q.items() if k not in ("tapes","outcomes")}}!=b
                or q["own_points"]>=9 or q["cut_seat"]==a["seat"] or loss<1
                or (exact and (q["cut_seat"]!=q["old_award"] or q["old_award"]==q["new_award"]))
                or (not exact and (q["key"]!="trail" or loss<2))
                or q["direction"] not in ("cut>plain","plain>cut")
                or len(moves)!=2 or moves[0]==moves[1] or any(k!="settlement" or len(arg)!=1 for k,arg in moves)
                or q["tapes"]!=t.p.keys(a,n) or seen.intersection(q["tapes"]) or len(q["outcomes"])!=n
                or any(len(pair)!=2 or any(w not in (0,1) or end<q["turn"] for w,end in pair)
                       for pair in q["outcomes"])):
                raise ValueError("Unexpected terminal label")
            seen.update(q["tapes"])
    model=get("model",False)
    if model!=t.learner.fit(rows["fit"]):
        raise ValueError("Fit-only rebuild differs")
    stats=t.metrics(rows["hold"],model)
    if stats!=r["hold"] or t.passes(stats)!=r["diagnostic_pass"]:
        raise ValueError("Held results differ")
    return dict(board_disjoint=True,fit_menus=len(rows["fit"]),held_menus=len(rows["hold"]),
                terminal_branches=2*len(seen),signed_diagnostics={k:diagnostics(v) for k,v in rows.items()})


def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument("report",type=Path)
    a.add_argument("output",type=Path)
    a=a.parse_args()
    save(a.output,audit(a.report))


if __name__=="__main__":
    main()
