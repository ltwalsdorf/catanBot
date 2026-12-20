"""Rank the next economic action using the actual, uninterrupted economic prefix."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from os import getenv
from pathlib import Path
from subprocess import check_output

from simulator import Action
from train_expert_disagreement import fit, locked, predict
import train_phase_adapter_rank as proposals
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_coverage_first_rank as core

SEED, BOARDS = 45247000, 72
QUOTA = {"fit":8,"hold":6}
TAPES = {"fit":4,"hold":6}
KEYS = ("seed","order","seat","strict")
PREFIX = ("city","settlement","road","bank")
BUCKETS = tuple(f"{s}:{f}" for s in ("construction","exchange") for f in ("paid","wait"))
MARGIN = .04
HEADS = ("plain","history","placebo")


def economical(v,a):
    return v.phase=="main" and v.offer is None and a.kind in PREFIX


def vector(v,a):
    root=core.initial(v)
    return dict(turn=v.turn,seat=v.seat,action=core.packed(a),hand=list(v.hand),
                sig=list(core.signature(v,Action("end"),root)))


def menu(bot,v,a,i,before,seen):
    if before is None or v.turn!=before["turn"] or v.seat!=before["seat"] or i==0:
        return {}
    previous=before["action"][0]
    style="exchange" if previous=="bank" else "construction"
    if all(style+":"+f in seen for f in ("paid","wait")):
        return {}
    opts=proposals.menu(bot,v,a,i,{})
    if not opts:
        return {}
    now=core.signature(v,Action("end"),core.initial(v))
    h=[*(int(previous==j) for j in PREFIX),
       *((x-y)/4 for x,y in zip(v.hand,before["hand"],strict=True)),
       *((x-y)/5 for x,y in zip(now,before["sig"],strict=True))]
    return {style+":"+p["family"]:{**p,"prefix":before,"h":h} for p in opts.values()
            if style+":"+p["family"] not in seen}


def traverse(keys,stop=None):
    s=core.source(*keys)
    p=keys[2]
    found={}
    before=None
    for i in range(20000):
        if s.game.winner is not None or (stop is None and len(found)==len(BUCKETS)):
            return {**dict(zip(KEYS,keys,strict=True)),"menus":found}
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        eligible=p==v.seat and not guard and not locked(bot)
        if stop==i:
            return (s,a,menu(bot,v,a,i,before,{}) if eligible else {})
        if eligible:
            found.update(menu(bot,v,a,i,before,found))
        before=vector(v,a) if eligible and economical(v,a) else None
        s.advance(a)
    raise ValueError("Unfinished source")


def coverage(rows):
    return {str(int(s)):{k:dict(games=sum(k in r["menus"] for r in rows if r["strict"]==s),
                boards=len({r["seed"] for r in rows if r["strict"]==s and k in r["menus"]}))
            for k in BUCKETS} for s in (False,True)}


def select(rows,fold):
    out=[]
    for strict in (False,True):
        used=set()
        for k in BUCKETS:
            pool=[r for r in rows if r["strict"]==strict and k in r["menus"]]
            boards=set()
            balance=Counter()
            for _ in range(QUOTA[fold]):
                avail=[r for r in pool if r["seed"] not in boards and (r["seed"],r["seat"]) not in used]
                if not avail:
                    return []
                r=min(avail,key=lambda q:(balance["seat",q["seat"]]+balance["order",q["order"]],
                                           sha256(f'{k}/{q["seed"]}/{q["seat"]}'.encode()).digest()))
                boards.add(r["seed"])
                used.add((r["seed"],r["seat"]))
                balance.update([("seat",r["seat"]),("order",r["order"])])
                out.append({**{x:r[x] for x in KEYS},"bucket":k,"position":r["menus"][k]})
    return out


def label(job):
    r,n=job
    p=r["position"]
    i=p["step"]
    s,a,repeat=traverse(tuple(r[k] for k in KEYS),i)
    if repeat.get(r["bucket"])!=p:
        raise ValueError("Exact uninterrupted prefix did not replay")
    k,args=p["actions"][1]
    b=Action(k,tuple(args))
    mask=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(mask*16,mask*16+n))
    return {**r,"position":{**p,"tapes":tapes,"rollouts":[[branch(s,m,z,r["seat"]) for m in (a,b)] for z in tapes]}}


def train(rows):
    cells=defaultdict(list)
    for i,r in enumerate(rows):
        cells[r["strict"],r["bucket"]].append(i)
    donor={}
    for cell in cells.values():
        for j,i in enumerate(cell):
            donor[i]=rows[cell[(j+1)%len(cell)]]["position"]["h"]
    result={}
    for head in HEADS:
        pack=[]
        for i,r in enumerate(rows):
            p=r["position"]
            extra=[] if head=="plain" else (p["h"] if head=="history" else donor[i])
            pack.append({"position":{**p,"x":p["x"]+extra}})
        result[head]=fit(pack)
    return result


def metrics(rows,models):
    out={}
    for strict in (False,True):
        c=Counter()
        for r in rows:
            if r["strict"]!=strict:
                continue
            p=r["position"]
            flags={h:predict(models[h],p["x"]+([] if h=="plain" else p["h"]))>=MARGIN for h in HEADS}
            c["menus"]+=1
            c["pairs"]+=len(p["rollouts"])
            for ref in ("plain","placebo"):
                c["history_vs_"+ref]+=flags[ref]!=flags["history"]
            for h,use in flags.items():
                c[h+"_edits"]+=use
            for i,ab in enumerate(p["rollouts"]):
                c["anchor"]+=ab[0][0]
                c["always"]+=ab[1][0]
                for h,use in flags.items():
                    c[h]+=ab[use][0]
                    c[h+("_first" if i<len(p["rollouts"])//2 else "_second")]+=ab[use][0]-ab[0][0]
        out[str(int(strict))]=dict(c)
    return out


def gate(totals):
    return all(t["history_vs_plain"]>=4 and t["history_vs_placebo"]>=4
               and t["history"]>=max(t[k] for k in ("anchor","always","plain","placebo"))+2
               and min(t["history_first"],t["history_second"])>=0 for t in totals.values())


def jobs(fold):
    start=SEED+2000*int(fold=="hold")
    return [(start+i,i%6,p,s) for i in range(BOARDS) for p in range(4) for s in (False,True)]


def pins():
    d=Path("docs")
    cat={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    champ,graph=[(d/cat[k]["path"]).read_bytes() for k in (core.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=core.PIN:
        raise ValueError("Wrong incumbent")
    source={k:sha256(b).hexdigest() for k,b in dict(champion=champ,graph=graph,
                   simulator=Path("simulator.py").read_bytes(),job=Path(__file__).read_bytes()).items()}
    return (str(d/"runtime"),json.loads(champ),graph),source


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=int(getenv("CATAN_WORKERS","7")))
    a=ap.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    initargs,source=pins()
    report=dict(seed=SEED,boards=BOARDS,quotas=QUOTA,tapes=TAPES,files={},coverage={},gate=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),pins=source)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=initargs) as pool:
        for fold in ("fit","hold"):
            rows=list(pool.map(traverse,jobs(fold),chunksize=2))
            report["files"][fold+"_census"]=core.write_raw(a.output.with_suffix(f".{fold}-census.json.gz"),rows)
            report["coverage"][fold]=coverage(rows)
            selected=select(rows,fold)
            print(fold,report["coverage"][fold],"selected",len(selected),flush=True)
            if not selected:
                report["decision"]=f"{fold}: insufficient execution-prefix support"
                break
            labels=list(pool.map(label,((r,TAPES[fold]) for r in selected),chunksize=1))
            report["files"][fold+"_labels"]=core.write_raw(a.output.with_suffix(f".{fold}-labels.json.gz"),labels)
            if fold=="fit":
                m=train(labels)
                path=a.output.with_suffix(".model.json")
                save(path,m)
                report["files"]["model"]=sha256(path.read_bytes()).hexdigest()
            report[fold]=metrics(labels,m)
            print(fold,report[fold],flush=True)
            if fold=="hold":
                report["gate"]=gate(report[fold])
                report["decision"]="Queue 1008-game prospective performance comparison" if report["gate"] else "Executed prefix did not clear diagnostic gate"
    save(a.output,report)


if __name__=="__main__":
    main()
