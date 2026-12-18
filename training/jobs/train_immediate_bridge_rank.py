"""Fit only the well-covered immediate-point bridge stratum of Ch331's unlabeled plan."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

from collect_search_teacher import init
from fit_dense_value import CONTROL,PIN
from train_coverage_first_rank import write_raw
import train_dual_point_menu_rank as t
from train_planning_v2 import save

PLAN="5f6f57e64ccdfa63c924373985bbca330ff0d065aa8be707ba4a048e0d2d3e29"


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("plan",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    b=a.plan.read_bytes()
    if sha256(b).hexdigest()!=PLAN:
        raise ValueError("Wrong frozen plan")
    raw=json.loads(decompress(b))
    rows={k:[r for r in rs if r["group"]=="bridge"] for k,rs in raw.items()}
    if any(sum(r["strict"]==s for r in v)!=14 for v in rows.values() for s in (True,False)):
        raise ValueError("Bridge support check failed")
    cat={x["id"]:x for x in json.loads(Path("docs/bots.json").read_text())}
    champ=(Path("docs")/cat[CONTROL]["path"]).read_bytes()
    graph=(Path("docs")/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=PIN:
        raise ValueError("Wrong incumbent")
    meta=dict(plan=PLAN,tapes=t.TAPES,ridge=t.RIDGE,margin=t.MARGIN,stratum="bridge-only",
              branches_min_edit_gate=4,
              decision="require positive win deltas vs incumbent and no regression vs compact in both regimes")
    save(a.output.with_suffix(".plan.json"),meta)
    hashes={}
    labels={}
    models={}
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=("docs/runtime",json.loads(champ),graph)) as pool:
        for k in ("fit","hold"):
            labels[k]=list(pool.map(t.simulate_row,[(r,models) for r in rows[k]]))
            hashes[k]=write_raw(a.output.with_suffix(f".{k}.json.gz"),labels[k])
            if k=="fit":
                models={n:t.fit(labels[k],c) for n,c in (("compact",False),("context",True))}
                m=a.output.with_suffix(".model.json")
                save(m,models)
                hashes["model"]=sha256(m.read_bytes()).hexdigest()
                print("fit frozen",hashes["model"],flush=True)
    stats=t.metrics(labels["hold"],models)
    total=sum(len(x) for v in labels.values() for r in v for x in r["outcomes"])
    ready=all(x["context_edits"]>=4 and x["context"]>x["incumbent"] and x["context"]>=x["compact"]
              for x in stats.values())
    save(a.output,dict(meta=meta,hashes=hashes,held=stats,branches=total,diagnostic_pass=ready))
    print(json.dumps(stats),flush=True)


if __name__=="__main__":
    main()
