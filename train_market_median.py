"""Exploratory whole-game comparison of independently exposed median gates."""
import argparse,gzip,json
from hashlib import sha256
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from audit_market_reserve_sensitivity import cuts
from train_market_reserve import ARCH,BAND,calibrate,init
from fit_dense_value import CONTROL,PIN
from train_planning_v2 import paired,save
import train_discard_horizon as core

PANELS={"ordinary":(BAND+11000,48,"strong"),"conservative":(BAND+12000,36,"conservative")}

def run():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("pages","source","raw","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    main=a.pages/"models"/(CONTROL+".json")
    assert sha256(main.read_bytes()).hexdigest()==PIN
    base=json.loads(main.read_text())
    cat={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    source=json.load(gzip.open(a.source,"rt"))["forecast"]
    weights,*_=calibrate(source)
    ts=cuts(source,weights)
    names=("state","market")
    models=[(n,{**base,"architecture":ARCH,"market_reserve":{"weights":w,"cut":t}})
            for n,w,t in zip(names,weights,ts)]+[("incumbent",base)]
    rows={}
    with ProcessPoolExecutor(max_workers=7,initializer=init,initargs=(str(a.pages/"runtime"),base,graph)) as pool:
        for k,(s,n,m) in PANELS.items():
            rows[k]=core.run(pool,models,s,n,m)
    with a.raw.open("wb") as f,gzip.GzipFile(fileobj=f,mode="wb",mtime=0,filename="") as z:
        z.write((json.dumps(rows,sort_keys=True,separators=(",",":"))+"\n").encode())
    result={k:dict(wins={a:sum(x[1] for x in v) for a,v in d.items()},
                   unfinished={a:sum(x[3] for x in v) for a,v in d.items()},
                   vs_live=paired(d["market"],d["incumbent"]),vs_state=paired(d["market"],d["state"]))
            for k,d in rows.items()}
    save(a.output,dict(experiment="228-median-fit",diagnostic_only=True,panels=PANELS,cutoffs=ts,
        incumbent=CONTROL,incumbent_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),
        design="Separate exploratory study after observing saturation in the preregistered head. Fixed original fit-only median cutoffs and original fit-only weights; gauge whole-game response on fresh untouched seeds with same public model and live comparators. No model qualifies from this panel.",
        results=result,raw=dict(path=str(a.raw),sha256=sha256(a.raw.read_bytes()).hexdigest())))
    print(result,flush=True)
if __name__=="__main__":run()
