"""Paired natural-game tests of the locked fitted exact-closure policies."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import gzip,json
from hashlib import sha256
from pathlib import Path

from fit_dense_value import CONTROL,PIN
from fit_literal_closure import init
import train_discard_horizon as core
from train_planning_v2 import save

PANELS={"ordinary":(26549000,54,"strong"),"strict":(26550000,30,"conservative")}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--fit",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    docs=Path("docs")
    idx={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    live=(docs/idx[CONTROL]["path"]).read_bytes()
    if sha256(live).hexdigest()!=PIN:raise ValueError("Wrong incumbent")
    champ=json.loads(live);graph=(docs/idx["graph-imitation"]["path"]).read_bytes()
    report=json.loads(a.fit.read_text())
    choices={"incumbent":champ,**report["profiles"]}
    meta=json.loads(json.dumps(dict(source_sha256=sha256(a.fit.read_bytes()).hexdigest(),panels=PANELS,choices=choices)))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==json.loads(json.dumps(v)) for k,v in meta.items())
    raw=r.setdefault("raw",{})
    with ProcessPoolExecutor(7,initializer=init,initargs=(str(docs/"runtime"),champ,graph)) as pool:
        for k,(s,n,mode) in PANELS.items():
            if k not in raw:
                raw[k]=core.run(pool,list(choices.items()),s,n,mode,k+"_partial",a.output,r)
            r[k]={m:core.describe({"candidate":raw[k][m],"incumbent":raw[k]["incumbent"]},s,n)
                  for m in ("static","context")}
            for m in r[k]:r[k][m].pop("results")
            r[k+"_against_static"]=core.describe({"candidate":raw[k]["context"],"incumbent":raw[k]["static"]},s,n)["paired"]
            save(a.output,r)
            print(k,{m:v["summary"] for m,v in r[k].items()},flush=True)
    fit=r["ordinary"]["context"]["paired"]
    supported=not any(z[3] for panel in raw.values() for seq in panel.values() for z in seq) and report["qualifying_support"] and fit["gain"]>=.015 and r["ordinary_against_static"]["gain"]>=.005
    r["decision"]="prospective validation warranted" if supported else "reject"
    z=a.output.with_suffix(".boards.json.gz")
    with z.open("wb") as f,gzip.GzipFile(fileobj=f,filename="",mtime=0,mode="wb") as g:
        g.write(json.dumps(raw,sort_keys=True,separators=(",",":")).encode())
    r["raw_sha256"]=sha256(z.read_bytes()).hexdigest()
    del r["raw"]
    save(a.output,r)


if __name__=="__main__":main()
