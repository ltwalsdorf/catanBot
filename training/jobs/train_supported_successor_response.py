"""Expand an outcome-free successor audit to supported natural prefixes."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import train_successor_response_rank as t
from train_planning_v2 import save

QUOTA={"fit":16,"hold":12}


def eligible(census):
    out={}
    for fold,rows in census.items():
        out[fold]=[]
        for r in rows:
            for kinds in t.joint.TRIPLES:
                a,b=(r["menus"].get(kinds[0]+">"+k) for k in kinds[1:])
                if a and b and a["step"]==b["step"] and a["actions"][0]==b["actions"][0]:
                    out[fold].append({**{k:r[k] for k in ("seed","order","seat","strict")},
                            "kinds":list(kinds),"position":dict(step=a["step"], turn=a["turn"],
                             actions=[a["actions"][0],a["actions"][1],b["actions"][1]],x=[a["x"],b["x"]])})
    return out


def schedule(probes):
    out={}
    for fold,rows in probes.items():
        out[fold]=[]
        for strict in (False,True):
            q=[r for r in rows if r["strict"]==strict and any(r["prefix_probe"])]
            q.sort(key=lambda r:sha256(repr(r).encode()).digest())
            boards,seats,orders,kinds=Counter(),Counter(),Counter(),Counter()
            if len({r["seed"] for r in q})<QUOTA[fold]:
                return {}
            for _ in range(QUOTA[fold]):
                r=min(q,key=lambda x:(boards[x["seed"]],kinds[tuple(x["kinds"])],seats[x["seat"]],orders[x["order"]]))
                q.remove(r)
                out[fold].append(r)
                boards[r["seed"]]+=1
                seats[r["seat"]]+=1
                orders[r["order"]]+=1
                kinds[tuple(r["kinds"])]+=1
            if len(kinds)!=2 or min(kinds.values())<3:
                return {}
    return out


def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument("census_report",type=Path)
    a.add_argument("output",type=Path)
    a=a.parse_args()
    baseline=json.loads(a.census_report.read_bytes())
    base_meta=baseline["meta"]
    if baseline["opened_labels"] or base_meta["source_sha256"]!=sha256(Path(t.__file__).read_bytes()).hexdigest():
        raise ValueError("Require outcome-free pinned census")
    cb=a.census_report.with_suffix(".census.json.gz")
    census=t.p.read(cb,baseline["census_sha256"],True)
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_bytes())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (t.p.CONTROL,"graph-imitation")]
    if (sha256(champ).hexdigest()!=t.p.PIN or sha256(graph).hexdigest()!=base_meta["graph_sha256"]
        or sha256(Path("simulator.py").read_bytes()).hexdigest()!=base_meta["simulator_sha256"]):
        raise ValueError("Pinned runtime differs")
    def raw(k,d):
        return t.c.write_raw(a.output.with_suffix("."+k+".json.gz"),d)
    with ProcessPoolExecutor(7,initializer=t.init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        probes={f:list(pool.map(t.probe,rows)) for f,rows in eligible(census).items()}
        plan=schedule(probes)
        report=dict(census_sha256=baseline["census_sha256"],source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                    probes_sha256=raw("probes",probes),plan_sha256=raw("plan",plan),diagnostic_pass=False)
        print("supported plan", {f:len(r) for f,r in plan.items()},flush=True)
        if plan:
            def collect(f):
                out=[]
                for i,row in enumerate(pool.map(t.labels,((r,t.TAPES[f]) for r in plan[f])),1):
                    out.append(row)
                    if i%8==0:
                        print(f,i,flush=True)
                return out
            fit=collect("fit")
            model=t.fit(fit)
            m=a.output.with_suffix(".model.json")
            save(m,model)
            report.update(fit_sha256=raw("fit",fit),model_sha256=sha256(m.read_bytes()).hexdigest())
            print("model frozen",report["model_sha256"],flush=True)
            hold=collect("hold")
            scores=t.stats(hold,model)
            report.update(hold_sha256=raw("hold",hold),hold=scores,diagnostic_pass=t.passes(scores))
    save(a.output,report)
    print("done",report["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
