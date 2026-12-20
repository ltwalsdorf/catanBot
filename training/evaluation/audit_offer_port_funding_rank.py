"""Check settlement frontier archive provenance, fitting and exact paired replay."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from gzip import open as gzopen
from hashlib import sha256
import json
from pathlib import Path

from train_planning_v2 import save
import train_offer_port_funding_rank as job

fw=job.framework


def require(ok,message):
    if not ok:
        raise ValueError(message)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    with gzopen(p) as f:
        return json.load(f)


def funnel(keys):
    s=job.core.source(*keys)
    c=Counter()
    for i in range(20000):
        if s.game.winner is not None:
            return dict(c)
        bot,v=s.decision()
        guard=job.locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and a.kind=="offer":
            c["focal offers"]+=1
            if (not guard and not job.locked(bot) and v.phase=="main" and v.offer is None
                    and 3<=v.scores[v.seat]<=7 and max(v.scores)<9
                    and not any(m.kind in job.POINTS for m in v.actions)):
                c["protected stage"]+=1
                rival,give,take=a.args
                if rival is not None and sum(give)==sum(take)==1 and v.scores[rival]>=5:
                    c["exact-price eligible rival"]+=1
                    if (job.available_goals(v,rival) and
                        min(job.bank_rate(v.board.ports,v.buildings,rival,k) for k in range(5))<4):
                        c["rival port and point route"]+=1
                        if sum(h>0 and k!=take.index(1) for k,h in enumerate(v.hand))>=3:
                            c["three payable kinds"]+=1
                            if job.capture(bot,v,a,i):
                                c["qualified"]+=1
        s.advance(a)
    raise ValueError("Unfinished audit source")


def audit(path):
    report=json.loads(path.read_bytes())
    files={}
    for key,h in report["files"].items():
        if key=="model":
            p=path.with_suffix(".model.json")
        else:
            fold,kind=key.split("_")
            p=path.with_suffix(f".{fold}-{kind}.json.gz")
        require(digest(p)==h,f"Archive hash mismatch: {key}")
        files[key]=p
    job.configure()
    init,pins=job.setup()
    require(report["pins"]==pins,"Engine or job pin mismatch")
    job.ref.core.core.init(*init)
    model=json.loads(files["model"].read_bytes()) if "model" in files else None
    used_boards,used_tapes=set(),set()
    label_count={}
    replayed=0
    for fold in ("fit","hold"):
        if f"{fold}_census" not in files:
            require(not report["gate"] and fold=="hold","Missing census")
            break
        rows=read(files[f"{fold}_census"])
        require([tuple(r[k] for k in job.ref.KEYS) for r in rows]==fw.jobs(fold),"Wrong seat/order schedule")
        for r in rows:
            require(set(r["menus"]) <= {"port"},"Unexpected nomination bucket")
            if not r["menus"]:
                continue
            p=r["menus"]["port"]
            q=[a[1] for a in p["actions"]]
            require(len(q)==3 and len({m[0] for m in q})==1 and q[0][2]==q[1][2]==q[2][2]
                    and all(sum(m[1])==sum(m[2])==1 for m in q)
                    and len({tuple(m[1]) for m in q})==3,"Illegal study menu contrast")
            a,t,b=p["profiles"]
            require(all(b[1]+.06<=g[1] and b[0]<=g[0]+.02 for g in (a,t)),
                    "Invalid reduction in opponent funding")
        boards={r["seed"] for r in rows}
        require(not used_boards & boards,"Board overlap")
        used_boards.update(boards)
        require(report["coverage"][fold]==fw.coverage(rows),"Coverage mismatch")
        expected=fw.select(rows,fold)
        label_count[fold]=len(expected)
        if not expected:
            require(not report["gate"] and f"{fold}_labels" not in files,"Unexpected labels")
            cells=set()
            for r in rows:
                for bucket in r["menus"]:
                    cell=(r["strict"],bucket)
                    if cell not in cells:
                        again=job.census(tuple(r[k] for k in job.ref.KEYS))
                        require(again==r,"Exact trade funding census replay mismatch")
                        cells.add(cell)
            replayed+=len(cells)
            break
        data=read(files[f"{fold}_labels"])
        require(len(data)==len(expected),"Incorrect label count")
        for strict in (False,True):
            selected=[q for q in data if q["strict"]==strict]
            require(len({q["seed"] for q in selected})==len(selected),"A board contributed twice to a lineup")

        cells=set()
        for r,q in zip(data,expected,strict=True):
            p=r["position"]
            require({**r,"position":{k:v for k,v in p.items() if k not in ("tapes","rollouts")}}==q,
                    "Label assigned to the wrong prefix")
            require(len(p["tapes"])==len(p["rollouts"])==job.TAPES[fold],"Tape count mismatch")
            require(all(len(ab)==3 and all(len(t)==5 and all(x in (0,1) for x in t[:4]) for t in ab) for ab in p["rollouts"]),
                    "Nonterminal or malformed records")
            key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+p["step"]
            require(p["tapes"]==list(range(key*16,key*16+job.TAPES[fold])),
                    "Tape IDs not derived from the exact position")
            t=set(p["tapes"])
            require(len(t)==job.TAPES[fold] and not t & used_tapes,"Tape reuse")
            used_tapes.update(t)
            cell=(q["strict"],q["bucket"])
            if cell not in cells:
                require(job.label((q,job.TAPES[fold]))==r,"Terminal replay mismatch")
                cells.add(cell)
                replayed+=1
        if fold=="fit":
            require(job.ref.fit_heads(data)==model,"Fit uses different data")
        check={str(int(s)):{name:[sum(z[j][k] for r in data if r["strict"]==s
                                    for z in r["position"]["rollouts"]) for j in range(3)]
                            for name,k in (("exact",1),("built",3))} for s in (False,True)}
        require(report[fold+"_negotiations"]==check,"Negotiation tallies mismatch")
        m=fw.metrics(data,model)
        require(job.renamed(m)==report[fold],"Decision tallies mismatch")
        require(all(v["total"]["matched_edits"]==v["total"]["port_edits"] for v in report[fold].values()),
                "Different head edit budgets")
        if fold=="hold":
            require(fw.gate(m)==report["gate"],"Incorrect diagnostic gate")
    result=dict(report_sha256=digest(path),boards=len(used_boards),labels=label_count,
                exact_menu_replays=replayed,passed=True)
    if not label_count.get("fit"):
        subset=[q for q in fw.jobs("fit") if (q[0]-job.SEED)//6 in (0,8)]
        counts={"0":Counter(),"1":Counter()}
        with ProcessPoolExecutor(7,initializer=job.core.core.init,initargs=init) as pool:
            for q,c in zip(subset,pool.map(funnel,subset,chunksize=2),strict=True):
                counts[str(int(q[3]))].update(c)
        result.update(funnel=counts,funnel_boards=len({q[0] for q in subset}))
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    r=audit(a.input)
    save(a.output,r)
    print(r)
