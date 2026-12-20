"""Rebuild the fit-only comparison and replay untouched paired swings."""
import argparse
from pathlib import Path
import json
from train_planning_v2 import save
import train_paired_swing_rank as j


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def audit(path):
    r=json.loads(path.read_bytes())
    files={k:path.with_suffix(s) for k,s in dict(model=".model.json",census=".census.json.gz",
                                                labels=".labels.json.gz").items()}
    require(all(j.digest(files[k])==d for k,d in r["files"].items()),"Archive hash mismatch")
    data,prov,tapes=j.corpus()
    model=json.loads(files["model"].read_bytes())
    require(prov==r["provenance"] and len(data)==r["menus"] and model==j.fit_models(data),"Fit reconstruction mismatch")
    init,pins=j.pins()
    require(pins==r["pins"],"Code or engine mismatch")
    census=j.read(files["census"])
    require([tuple(s[k] for k in j.ref.KEYS) for s in census]==j.jobs(),"Unbalanced holdout schedule")
    require(j.ref.coverage(census)==r["coverage"],"Coverage mismatch")
    picked=j.ref.select(census,"hold")
    replayed=set()
    if picked:
        labels=j.read(files["labels"])
        j.CORE.core.init(*init)
        for q,l in zip(picked,labels,strict=True):
            p=l["position"]
            require({**l,"position":{k:v for k,v in p.items() if k not in ("tapes","rollouts")}}==q,
                    "Label belongs to a different menu")
            t=set(p["tapes"])
            require(len(t)==len(p["tapes"])==len(p["rollouts"])==j.TAPES and not tapes&t,"Duplicate or missing tapes")
            tapes.update(t)
            k=(q["strict"],q["bucket"])
            if k not in replayed:
                require(j.ref.label((q,j.TAPES))==l,"Exact simulated replay mismatch")
                replayed.add(k)
        result=j.metrics(labels,model)
        require(result==r["result"] and j.clears(result)==r["gate"],"Diagnostic reconstruction mismatch")
        require(all(v["softmax_edits"]==v["matched_edits"] for v in result.values()),"Different edit counts")
    else:
        require(not r["gate"] and "labels" not in r["files"],"Unexpected unsupported result")
    return dict(report_sha256=j.digest(path),fit_menus=len(data),held_menus=len(picked),
                exact_replays=len(replayed),passed=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    q=audit(a.input)
    save(a.output,q)
    print(q)
