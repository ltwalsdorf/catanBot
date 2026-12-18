"""Check sampling, legal literal terms, terminal pairs and fit-only weights."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

import train_reject_only_premium_rank as t
from audit_substitute_counter_rank import require

core = t.core


def verify(report):
    r = json.loads(report.read_bytes())
    d = {}
    for k, digest in r["hashes"].items():
        b = report.with_suffix(".model.json" if k=="model" else f".{k}.json.gz").read_bytes()
        require(sha256(b).hexdigest()==digest,"File digest")
        d[k] = json.loads(b if k=="model" else decompress(b))
    jobs = t.schedule(r["meta"]["seed"])
    require(core.stable(jobs)==r["meta"]["schedule"],"Different planned census")
    require(not ({z[0] for z in jobs["fit"]} & {z[0] for z in jobs["hold"]}),"Leaked boards")
    for k, p in jobs.items():
        require([tuple(z["job"]) for z in d["census"][k]]==p,"Source job mismatch")
        require(t.select_rows(d["census"][k],t.CAP[k])==d["plan"][k],"Sampling changed")
        require({g:len(v) for g,v in d["plan"][k].items()}==r["counts"][k],"Support differs")
    keys = set()
    if r["supported"]:
        models = {k:core.fit(d["fit"],v["trade_weight"]) for k,v in d["model"].items()}
        require(models==d["model"],"Model not reproducible from fit data")
        for k, groups in d["plan"].items():
            for rr, row in zip((x for g in groups.values() for x in g),d[k],strict=True):
                m = row["menu"]
                require(rr==row["row"] and core.stable(m)==rr["digest"],"Unplanned menu")
                maker, seat, pay, good = m["offer"]
                reject, neutral, premium = m["moves"]
                require(reject==["reject",[]] and rr["group"]=="reject","Non-reject intervention")
                require(neutral[0]==premium[0]=="counter" and neutral[1][:2]==premium[1][:2]==[maker,good]
                        and sum(neutral[1][2])==1 and neutral[1][2]!=pay
                        and premium[1][2]==[a+b for a,b in zip(neutral[1][2],pay,strict=True)],
                        "Mismatched terms")
                require(len(row["keys"])==core.TAPES,"Invalid tape count")
                for i,(key, results) in enumerate(zip(row["keys"],row["outcomes"],strict=True)):
                    require(key not in keys and len(results)==3 and key==int(core.stable(
                        "reject-only-premium-v1",rr["job"],rr["step"],i)[:15],16),"Unpaired or duplicate tape")
                    keys.add(key)
                    a,b,c=results
                    require(not a["any_trade"] and a["reply"]=="reject","Broken rejection control")
                    for j,v in enumerate(results):
                        require(v["turn"]>=m["turn"] and v["win"] in (0,1),"Incomplete branch")
                        require(not v["exact_trade"] or (v["any_trade"] and v["reply"]=="accept" and v["net"]==j-1),
                                "Closure is not exact or net card count wrong")
                    require(not rr["job"][3] or not c["exact_trade"],"Strict guardrail accepted net loss")
        held, ci=t.measure(d["hold"],models)
        require((held,ci)==(r["held"],r["paired_ci"]),"Held metrics differ")
        require(t.gate(held,ci)==r["diagnostic_pass"],"Wrong diagnostic result")
    else:
        require(set(d)=={"census","plan"} and not r["held"],"Opened outcomes without support")
    require(3*len(keys)==r["branches"],"Incorrect branch count")
    return dict(verified=True,branches=3*len(keys),paired_futures=len(keys),held=r["held"],
                paired_ci=r["paired_ci"],diagnostic_pass=r["diagnostic_pass"])


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    core.save(a.output,verify(a.report))
