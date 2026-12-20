"""Audit opening-source balance, leakage, fits and exact replays."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

from audit_menu_lap_funding_rank import digest,read,require
from train_planning_v2 import save
import train_graph_opening_state_mix_rank as job


def audit(path):
    r=json.loads(path.read_text())
    init,pins=job.setup()
    require(r["pins"]==pins and r["boards"]==job.BOARDS and r["seed"]==job.SEED,"Invalid experiment pins")
    files={k:path.with_suffix(".model.json" if k=="model" else "."+k.replace("_","-")+".json.gz")
           for k in r["files"]}
    for k,q in files.items():
        require(digest(q)==r["files"][k],"Archive hash mismatch")
    model=json.loads(files["model"].read_text()) if "model" in files else None
    boards,tapes=set(),set()
    census=[]
    replays=[]
    counts={}
    for fold in ("fit","hold"):
        if fold+"_census" not in files:
            require(fold=="hold" and not r["gate"],"Unexplained missing census")
            break
        raw=read(files[fold+"_census"])
        expected=[(job.SEED+2000*(fold=="hold")+i,i%6,p,s,d) for i in range(job.BOARDS)
                  for p in range(4) for s in (False,True) for d in (False,True)]
        require([tuple(row[k] for k in job.KEYS) for row in raw]==expected,"Wrong board/seat/lineup census")
        group={q[0] for q in expected}
        require(not group&boards,"Fit/hold seed overlap")
        boards|=group
        require(job.coverage(raw)==r["coverage"][fold],"Coverage mismatch")
        for row in raw:
            op=row["opening"]
            require(len(op)==2 and all(a[0]==b[0]==k for (a,b),k in zip(op,("settlement","road"),strict=True)),
                    "Expected only first settlement and road")
            if not row["donor"]:
                require(all(a==b for a,b in op),"Natural opening was changed")
            if row["donor"] and row["menus"]:
                require(any(a!=b for a,b in op),"Donor state did not diverge")
            for p in row["menus"].values():
                a,b=(m[0] for m in p["actions"])
                require(a!=b and a in job.KINDS and b in job.KINDS and len(p["x"])==64
                        and p["key"]==p["stage"]+":"+a+">"+b,"Malformed candidate menu")
        sel=job.select(raw,fold)
        if not sel:
            require(not r["gate"] and fold+"_labels" not in files,"Labeled unsupported census")
            for d in (False,True):
                p=next(x for x in raw if x["donor"]==d)
                census.append(p)
            break
        data=read(files[fold+"_labels"])
        groups=set()
        used=set()
        for expect,record in zip(sel,data,strict=True):
            p=record["position"]
            require({**record,"position":{k:v for k,v in p.items() if k not in ("tapes","rollouts")}}==expect,
                    "Position acquired from wrong game")
            key=(((record["seed"]*4+record["seat"])*2+int(record["strict"]))*2+int(record["donor"]))*20000+p["step"]
            ts=list(range(16*key,16*key+job.TAPES[fold]))
            require(p["tapes"]==ts and not tapes.intersection(ts),"Tape overlap or mismatch")
            tapes.update(ts)
            require(len(p["rollouts"])==len(ts) and all(len(z)==2 and all(
                len(g)==2 and g[0] in (0,1) for g in z) for z in p["rollouts"]),"Missing terminal label")
            ds=(record["seed"],record["strict"])
            require(ds not in used,"Board repeated within a style")
            used.add(ds)
            k=record["strict"],record["donor"],p["stage"]
            if k not in groups:
                groups.add(k)
                replays.append(((expect,len(ts)),record))
        counts[fold]=len(data)
        m=job.metrics(data,model)
        require(len(data)==8*job.QUOTA[fold] and m==r[fold]
                and all(v["matched_edits"]==v["mixed_edits"] for v in m.values()),"Wrong quota or evaluation")
        if fold=="fit":
            require(job.fit(data)==model and set(x["fit_menus"] for x in model.values())=={24},
                    "Refit mismatch or unequal supervised sample budget")
        if fold=="hold":
            require(job.gate(m)==r["gate"],"Incorrect advancement result")
    with ProcessPoolExecutor(4,initializer=job.core.core.init,initargs=init) as pool:
        for (_,p),q in zip(replays,pool.map(job.label,[x for x,_ in replays]),strict=True):
            require(p==q,"Exact opening/menu/label replay failed")
        for p,q in zip(census,pool.map(job.run_source,[tuple(x[k] for k in job.KEYS) for x in census]),strict=True):
            require(p==q,"Exact census replay failed")
    return dict(passed=True,report_sha256=digest(path),boards=len(boards),matched_tapes=len(tapes),
                labels=counts,replayed_menus=len(replays),replayed_census=len(census))


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("--input",type=Path,required=True)
    a.add_argument("--output",type=Path,required=True)
    p=a.parse_args()
    out=audit(p.input)
    save(p.output,out)
    print(out)
