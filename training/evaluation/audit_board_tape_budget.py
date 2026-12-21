"""Audit source archives, equal budgets, independent fresh labels, and refits."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

import train_board_tape_budget as job
from train_planning_v2 import save


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def audit(p):
    data=json.loads(p.read_bytes())
    init,pins=job.setup()
    require(pins==data["pins"] and data["corpus"]==job.PIN,"Engine or corpus mismatch")
    job.ref.core.core.init(*init)
    archives=job.ref.archive_jobs(pins)
    corpus=job.history()
    touched=set()
    for (n,r),q in zip(archives,corpus,strict=True):
        pos=r["position"]
        require(q["study"]==n and all(r[k]==q[k] for k in job.ref.KEYS),"Wrong fitting position")
        require(all(q["position"][k]==pos[k] for k in ("actions","step","turn","tapes","stage")),
                "Wrong archived actions or tapes")
        require(q["position"]["rollouts"]==[[v[:2] for v in t] for t in pos["rollouts"]],"Wrong terminal outcomes")
        if n not in touched:
            require(job.ref.hrow((n,r))==q,"Archive public re-encoding changed")
            touched.add(n)
    def read(name,suffix):
        b=p.with_suffix(suffix).read_bytes()
        require(sha256(b).hexdigest()==data["files"][name],"Archive hash changed")
        return json.loads(decompress(b) if suffix.endswith(".gz") else b)
    heads=read("model",".model.json")
    require(job.train(corpus)==heads,"Unreproducible equal-budget models")
    rows=read("census",".census.json.gz")
    require([tuple(r[k] for k in job.ref.KEYS) for r in rows]==job.ref.jobs("hold"),"Wrong independent board schedule")
    require(not ({r["seed"] for r in rows}&{r["seed"] for r in corpus}),"Board overlap")
    require(job.ref.design.coverage(rows)==data["coverage"],"Census tallies changed")
    selected=job.ref.design.select(rows,"hold")
    replays=0
    if selected:
        labels=read("labels",".labels.json.gz")
        seen=set()
        used=set()
        for r,q in zip(selected,labels,strict=True):
            t=q["position"]
            want={**r,"study":0,"position":{**r["position"],"x":[r["position"]["x"]]}}
            require({**q,"position":{k:v for k,v in t.items() if k not in ("tapes","rollouts")}}==want,
                    "Wrong held prefix")
            require(t["tapes"]==job.ref.design.tapes(r,job.TAPES) and len(t["rollouts"])==job.TAPES
                    and not used.intersection(t["tapes"]),"Wrong or repeated held tapes")
            used.update(t["tapes"])
            require(all(len(pair)==2 and all(v[0] in (0,1) and v[1]>=t["turn"] for v in pair)
                        for pair in t["rollouts"]),"Malformed continuation")
            cell=(r["strict"],t["stage"])
            if cell not in seen:
                require(job.ref.label((r,job.TAPES))==q,"Held replay mismatch")
                seen.add(cell)
                replays+=1
        held=job.measure(labels,heads)
        require(held==data["held"] and data["gate"]==job.ready(held),"Decision tallies mismatch")
    else:
        require(not data["gate"] and "labels" not in data["files"],"Insufficient support")
    return dict(passed=True,report_sha256=sha256(p.read_bytes()).hexdigest(),fit_menus=len(corpus),
                archived_encodings=len(touched),held_menus=len(selected),exact_held_replays=replays)


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--input",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    result=audit(a.input)
    save(a.output,result)
    print(result)
