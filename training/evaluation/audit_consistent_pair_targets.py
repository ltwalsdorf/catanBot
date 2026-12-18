"""Verify frozen menus, matched terminal blocks and identical fit feature bases."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

from audit_substitute_counter_rank import require
import train_consistent_pair_targets as t


def verify(path):
    r=json.loads(path.read_bytes())
    d={}
    for k,h in r["hashes"].items():
        b=path.with_suffix(".model.json" if k=="model" else f".{k}.json.gz").read_bytes()
        require(sha256(b).hexdigest()==h,"Artifact digest mismatch")
        d[k]=json.loads(b if k=="model" else decompress(b))
    jobs=t.jobs(r["meta"]["seed"])
    require(t.stable(jobs)==r["meta"]["schedule"],"Changed schedule")
    require(not ({z[0] for z in jobs["fit"]}&{z[0] for z in jobs["hold"]}),"Board leaked")
    seen=set()
    branches=0
    for k,p in jobs.items():
        require([tuple(row[i] for i in ("seed","order","seat","strict")) for row in d["census"][k]]
                ==p,"Census does not match planned games")
        for row,z in zip(d["plan"][k],d[k],strict=True):
            m=z["position"]
            require(all(z[q]==v for q,v in row.items()) and t.stable(m)==row["menu_sha256"],"Unplanned menu")
            ac=m["actions"]
            require(len(ac)==len(row["families"]) and len({tuple([a["move"][0],*a["move"][1]]) for a in ac})==len(ac),
                    "Invalid alternative menu")
            require(len(z["keys"])==2 and len(z["outcomes"])==2,"Expected two streams")
            for h,(keys,values) in enumerate(zip(z["keys"],z["outcomes"],strict=True)):
                require(len(keys)==len(values)==t.BLOCK,"Wrong block size")
                for i,(key, v) in enumerate(zip(keys,values,strict=True)):
                    require(key not in seen and key==t.key(row,k+"-"+("a","b")[h],i),"Invalid tape")
                    require(len(v)==len(ac) and all(win in (0,1) and end>=m["turn"] for win,end in v),
                            "Incomplete branch")
                    seen.add(key)
                    branches+=len(v)
    counts,planned=t.plan(d["census"])
    require(planned==d["plan"] and counts==r["counts"],"Different frozen selection")
    models=t.fit(d["fit"])
    require(models==d["model"] and models["mean"]["scale"]==models["consistent"]["scale"],"Different fit basis")
    for k in ("fit","hold"):
        require(t.stats(d[k],models)==r["held" if k=="hold" else "fit"],"Summary differs")
    require(branches==r["branches"],"Terminal branch count mismatch")
    return dict(verified=True,branches=branches,paired_futures=len(seen),fit=r["fit"],held=r["held"])


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    t.c.save(a.output,verify(a.report))
