"""Descriptive confirmed-trade comparisons; never selects or promotes an arm."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

from train_planning_v2 import save
from train_quote_staleness import audit,init


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    assert r["decision"]=="reject: insufficient frozen-position contrast"
    catalog={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/catalog["graph-imitation"]["path"]).read_bytes()
    c=r["incumbent_config"]
    arms=[("resource",r["diagnostic_candidate"]),("clock",r["clock_control"]),("incumbent",c)]
    out={}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
                             initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        for j,mode in enumerate(("mixed","strict")):
            jobs=[(mode,i,23303000+100*j+i,f) for i in range(12) for f in range(4)]
            rows=list(pool.map(partial(audit,arms),jobs,chunksize=2))
            filtered=[x for x in rows if not any(k.get("unfinished") for k in x[-1].values())]
            out[mode]={"paired_games":len(filtered),"records":rows}
            for tag,_ in arms:
                out[mode][tag]={k:sum(x[-1][tag].get(k,0) for x in filtered) for k in
                        ("won","confirmed","net_cards","positive","negative","bank")}
            save(a.output,out)
            print(mode,{k:out[mode][k] for k,_ in arms},flush=True)


if __name__=="__main__":main()
