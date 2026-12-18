"""Rebuild pinned fit corpus, frozen ranker, and held terminal results."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import train_recent_pooled_economic_rank as t
from train_planning_v2 import save


def audit(path):
    r=json.loads(path.read_bytes())
    m=r["meta"]
    def read(suffix,k,z=False):
        return t.read(path.with_suffix(suffix),r[k+"_sha256"],z)
    data,boards=t.corpus(m["simulator_sha256"],m["graph_sha256"])
    if data!=read(".corpus.json.gz","corpus",True) or {str(k):v for k,v in Counter(
            q["archive"] for q in data).items()}!=r["fit_archives"]:
        raise ValueError("Fit corpus differs")
    models=read(".model.json","model")
    if models!={k:t.fit(data,k) for k in t.ARMS}:
        raise ValueError("Model not reproducible from fit only")
    census=read(".census.json.gz","census",True)
    expected=Counter((m["seed"]+i,i%6,s,b) for i in range(m["boards"]) for b in (False,True) for s in range(4))
    if (Counter(tuple(q[k] for k in ("seed","order","seat","strict")) for q in census)!=expected
        or boards.intersection(range(m["seed"],m["seed"]+m["boards"]))):
        raise ValueError("Incorrect fresh source census")
    gate,jobs=t.schedule(census)
    if gate!=r["gate"] or jobs!=read(".plan.json.gz","plan",True) or bool(jobs)!=r["labelled"]:
        raise ValueError("Held plan differed")
    if not jobs:
        if r["diagnostic_pass"] or "hold" in r:
            raise ValueError("Unsupported test")
        return dict(board_disjoint=True,fit_menus=len(data),held_menus=0,terminal_branches=0)
    labels=read(".rollouts.json.gz","rollouts",True)
    seen=set()
    for a,b in zip(labels,jobs,strict=True):
        p=a["position"]
        start=(((a["seed"]*4+a["seat"])*2+int(a["strict"]))*20000+p["step"])*32+16
        if ({**a,"position":{k:v for k,v in p.items() if k not in ("tapes","outcomes")}}!=b
            or p["tapes"]!=list(range(start,start+t.TAPES)) or seen.intersection(p["tapes"])
            or len(p["outcomes"])!=t.TAPES or
            any(len(pair)!=2 or any(w not in (0,1) or end<p["turn"] for w,end in pair)
                for pair in p["outcomes"])):
            raise ValueError("Invalid hold labels")
        seen.update(p["tapes"])
    hold=t.metrics(labels,models)
    if hold!=r["hold"] or t.ready(hold)!=r["diagnostic_pass"]:
        raise ValueError("Held result differs")
    errors={}
    bydir={}
    for strict in (False,True):
        group=[q["position"] for q in labels if q["strict"]==strict]
        errors[str(strict).lower()]={k:sum((t.predict(models[k],q["x"])-sum(b[0]-a[0] for a,b in q["outcomes"])/t.TAPES)**2
                                           for q in group)/len(group) for k in t.ARMS}
        bydir[str(strict).lower()]=dict(Counter(q["direction"] for q in labels if q["strict"]==strict))
    return dict(board_disjoint=True,fit_menus=len(data),held_menus=len(labels),
                terminal_branches=len(seen)*2,held_effect_mse=errors,held_menu_coverage=bydir)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    save(a.output,audit(a.report))


if __name__=="__main__":
    main()
