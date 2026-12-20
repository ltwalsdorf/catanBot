"""Check settlement frontier archive provenance, fitting and exact paired replay."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from gzip import open as gzopen
from hashlib import sha256
import json
from pathlib import Path

from train_planning_v2 import save
import train_robber_bank_ration_rank as job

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
    seat=keys[2]
    c=Counter()
    for i in range(20000):
        if s.game.winner is not None:
            return dict(c)
        bot,v=s.decision()
        guard=job.locked(bot)
        a=bot.choose(v)
        if v.seat==seat and v.phase=="robber":
            c["focal robber decisions"]+=1
            if (not guard and not job.locked(bot) and a.kind=="robber" and a in v.actions
                and a.args[1] is not None and max(v.scores)<9 and 3<=v.scores[seat]<=8):
                c["protected stage and victim available"]+=1
                if min(v.bank)<=4:
                    c["low public stock"]+=1
                    alt=[m for m in v.actions if m.kind=="robber" and m.args[1]==a.args[1]]
                    if len(alt)>=3:
                        c["three same-victim tiles"]+=1
                        av=bot.score(v,a)
                        if max(bot.score(v,m) for m in alt)<100 and sum(
                                m!=a and bot.score(v,m)>=av-9 for m in alt)>=2:
                            c["score eligible"]+=1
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
            require(set(r["menus"]) <= {"ration"},"Unexpected nomination bucket")
            if not r["menus"]:
                continue
            p=r["menus"]["ration"]
            require(p["seat"]==r["seat"] and len(p["actions"])==3 and
                    all(k=="robber" for k,_ in p["actions"]),"Invalid robber menu")
            tiles,victims=zip(*(a for _,a in p["actions"]),strict=True)
            require(len(set(tiles))==3 and len(set(victims))==1 and victims[0] is not None,
                    "Tile intervention changed the victim")
            w,j=p["weights"],p["seat"]
            def merit(x):
                return 5*x[j]-sum(a*b for a,b in zip(x,w,strict=True))
            g,n=p["gross"],p["net"]
            uplift=[merit(n[2])-merit(n[i])-merit(g[2])+merit(g[i]) for i in (0,1)]
            require(uplift==p["ration_uplift"] and min(uplift)>=6 and all(
                    merit(n[2])-merit(n[i])>=6 and n[2][j]>=n[i][j]-3 for i in (0,1)),
                    "Invalid bank-rationing nomination")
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
                        require(again==r,"Exact robber bank ration census replay mismatch")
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
            require(all(len(ab)==3 and all(len(t)==2 and t[0] in (0,1) for t in ab) for ab in p["rollouts"]),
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
        m=fw.metrics(data,model)
        require(job.renamed(m)==report[fold],"Decision tallies mismatch")
        require(all(v["total"]["matched_edits"]==v["total"]["ration_edits"] for v in report[fold].values()),
                "Different head edit budgets")
        if fold=="hold":
            require(fw.gate(m)==report["gate"],"Incorrect diagnostic gate")
    # Separate funnel audit, with no fitting or outcome labels.
    subset=[q for q in fw.jobs("fit") if (q[0]-job.SEED)//6 in (0,8)]
    counts={"0":Counter(),"1":Counter()}
    with ProcessPoolExecutor(7,initializer=job.core.core.init,initargs=init) as pool:
        for q,c in zip(subset,pool.map(funnel,subset,chunksize=2),strict=True):
            counts[str(int(q[3]))].update(c)
    return dict(report_sha256=digest(path),boards=len(used_boards),labels=label_count,
                exact_menu_replays=replayed,funnel_boards=len({q[0] for q in subset}),
                funnel=counts,passed=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    r=audit(a.input)
    save(a.output,r)
    print(r)
