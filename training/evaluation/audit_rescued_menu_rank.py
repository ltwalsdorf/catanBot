"""Audit controlled late-window and cross-family runner-up outcomes."""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit_coverage_first_rank import read
from train_planning_v2 import save
import train_rescued_menu_rank as t


def audit(r,c):
    m=r["meta"]
    for f,shift in (("fit",0),("hold",2000)):
        expected=Counter((m["seed"]+shift+i,i%6,s,b) for i in range(m["boards"]) for b in (False,True) for s in range(4))
        if Counter(tuple(row[k] for k in ("seed","order","seat","strict")) for row in c[f])!=expected:
            raise ValueError("Source games incomplete or unbalanced")
        for row in c[f]:
            for key,p in row["slots"].items():
                a,b=(q[0] for q in p["actions"])
                if (key!=p["pathway"]+"|"+p["cell"] or p["cell"]!=f'{p["band_objective"]}:{a}>{b}' or
                    a==b or t.route(p,p["empty_first"])!=p["pathway"] or
                    (p["empty_first"] is not None and not p["empty_first"]<p["step"])):
                    raise ValueError("Invalid recovered window provenance")
    gate,sub=t.schedule(c)
    if gate!=r["gate"] or set(sub)!=set(r["diagnostics"]):
        raise ValueError("Frozen plan not reproduced")
    return sub


def outcomes(path,result,sub,base):
    z=read(base.with_suffix(f".{path}.rollouts.json.gz"),result["rollout_sha256"],True)
    model=read(base.with_suffix(f".{path}.model.json"),result["model_sha256"])
    n=0
    for f,rows in z.items():
        seen=set(); matched=Counter()
        for r,q in zip(rows,sub[f],strict=True):
            p=r["position"]
            k=((r["seed"]*4+r["seat"])*20000+p["step"])*16
            if ({**r,"position":{k:v for k,v in p.items() if k not in ("rollouts","tapes")}}!=q or
                p["tapes"]!=list(range(k,k+t.TAPES)) or len(p["rollouts"])!=t.TAPES or
                any(len(y)!=2 or any(w not in (0,1) or end<p["turn"] for w,end in y) for y in p["rollouts"])):
                raise ValueError("Wrong terminal pair")
            item=(r["seed"],r["seat"],r["strict"])
            if item in seen: raise ValueError("Trajectory repeated in contrast")
            seen.add(item)
            matched[r["strict"],p["cell"]]+=1 if p["pathway"]=="first" else -1
            n+=2*t.TAPES
        if any(matched.values()):
            raise ValueError("Recovered and first-window groups unbalanced")
    if any(t.model(z["fit"],k=="context")!=model[k] for k in ("compact","context")):
        raise ValueError("Frozen model not reproduced")
    if t.metrics(z["hold"],model)!=result["hold"]:
        raise ValueError("Summary not reproduced")
    return n


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    c=read(a.report.with_suffix(".census.json.gz"),r["census_sha256"],True)
    sub=audit(r,c)
    counts={k:outcomes(k,v,sub[k],a.report) for k,v in r["diagnostics"].items()}
    if t.ready({k:v["hold"] for k,v in r["diagnostics"].items()})!=r["diagnostic_pass"]:
        raise ValueError("Diagnostic decision not reproduced")
    save(a.output,dict(board_disjoint=True,exact_matched_blocks=True,terminal_branches=counts))


if __name__=="__main__":
    main()
