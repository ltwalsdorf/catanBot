"""Learn whether a genuinely two-exchange maritime construction plan is worth executing."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from simulator import Action,COSTS,bank_rate
from planning_certified_finish import advance,initial,score,steps
from planning_v2 import production
from train_expert_disagreement import fit,locked,predict
from train_planning_v2 import save
from train_road_site_package_rank import branch
import train_coverage_first_rank as core

SEED=42947000
BOARDS=72
TAPES={"fit":4,"hold":6}
CAP={"fit":16,"hold":12}
FLOOR=8
KEYS=("seed","order","seat","strict")
ARMS=("anchor","first","two_swaps","build")
POINT=("city","settlement")
MARGIN=.035


def gap(hand,kind):
    return sum(max(0,a-b) for a,b in zip(COSTS[kind],hand,strict=True))


def plans(v):
    """Exactly two deficits, each reduced by one legal exchange; no speculative income."""
    p=v.seat
    root=initial(v)
    kinds={k for k in POINT if gap(v.hand,k)==2}
    if not kinds:
        return
    for a in v.actions:
        if a.kind!="bank":
            continue
        one=advance(root,p,v.board,a)
        closer={k for k in kinds if gap(one.hand,k)==1}
        if not closer:
            continue
        for b in steps(one,p,v.board):
            if b.kind!="bank":
                continue
            two=advance(one,p,v.board,b)
            for c in steps(two,p,v.board,bank=False):
                if c.kind in closer and score(advance(two,p,v.board,c),p)<10:
                    yield a,b,c,two


def capture(bot,v,a,i):
    p=v.seat
    if (v.phase!="main" or v.offer is not None or not 3<=v.scores[p]<=7 or max(v.scores)>=9
        or a.kind not in ("bank","road","buy","end") or a not in v.actions
        or any(m.kind in POINT for m in v.actions)):
        return None
    base=bot.score(v,a)
    if base>=100:
        return None
    pool=list(plans(v))
    if not pool:
        return None
    before=production(v.board,v.buildings,v.robber)[p]
    out=[]
    for f,s,b,t in pool:
        end=advance(t,p,v.board,b)
        prod=production(v.board,end.buildings,v.robber)[p]
        ratio=sum(bank_rate(v.board.ports,v.buildings,p,z.args[0]) for z in (f,s))
        new_rates=sum(bank_rate(v.board.ports,end.buildings,p,j)<bank_rate(v.board.ports,v.buildings,p,j)
                      for j in range(5))
        feat=[v.turn/90,v.scores[p]/10,max(v.scores)/10,sum(v.hand)/12,
              (bot.score(v,f)-base)/10,int(f==a),int(b.kind=="city"),sum(end.hand)/8,ratio/8,
              new_rates/5,*[u-w for u,w in zip(prod,before,strict=True)]]
        objective=(int(f!=a),-ratio,sum(prod),new_rates,sum(end.hand),-b.args[0],f.args,s.args)
        out.append((objective,dict(step=i,turn=v.turn,moves=[core.packed(j) for j in (a,f,s,b)],
                                   cost=ratio,x=feat)))
    return max(out,key=lambda z:z[0])[1]


def census(keys):
    s=core.source(*keys)
    p=keys[2]
    for i in range(20000):
        if s.game.winner is not None:
            return {**dict(zip(KEYS,keys,strict=True)),"position":None}
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        z=capture(bot,v,a,i) if p==v.seat and not guard and not locked(bot) else None
        if z is not None:
            return {**dict(zip(KEYS,keys,strict=True)),"position":z}
        s.advance(a)
    raise RuntimeError("Unfinished source")


def schedule(rows,fold):
    out=[]
    for strict in (False,True):
        pool=[r for r in rows if r["position"] is not None and r["strict"]==strict]
        if len({r["seed"] for r in pool})<FLOOR:
            return []
        seen=set()
        counts=Counter()
        while len(seen)<CAP[fold]:
            avail=[r for r in pool if r["seed"] not in seen]
            if not avail:
                break
            r=min(avail,key=lambda q:(counts["seat",q["seat"]]+counts["order",q["order"]],
                                       sha256(f'{q["seed"]}/{q["seat"]}'.encode()).digest()))
            out.append(r)
            counts.update([("seat",r["seat"]),("order",r["order"])])
            seen.add(r["seed"])
    return out


def label(job):
    r,n=job
    s=core.source(*(r[k] for k in KEYS))
    p=r["position"]
    for i in range(p["step"]+1):
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if i!=p["step"]:
            s.advance(a)
    if v.seat!=r["seat"] or guard or locked(bot) or capture(bot,v,a,i)!=p:
        raise ValueError("Illegal or changed source menu")
    a,f,q,b=[Action(k,tuple(x)) for k,x in p["moves"]]
    mask=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(mask*16,mask*16+n))
    arms=((a,),(f,),(f,q),(f,q,b))
    return {**r,"position":{**p,"tapes":tapes,
                   "rollouts":[[branch(s,m,z,r["seat"]) for m in arms] for z in tapes]}}


def models(rows):
    return {k:fit([{"position":{**r["position"],"rollouts":[[z[i],z[3]] for z in r["position"]["rollouts"]]}}
                   for r in rows]) for i,k in enumerate(ARMS[:-1])}


def metrics(rows,fitters):
    out={}
    for strict in (False,True):
        c=Counter()
        for r in rows:
            if r["strict"]!=strict:
                continue
            p=r["position"]
            c["positions"]+=1
            c["same_first"]+=p["moves"][0]==p["moves"][1]
            use=all(predict(f,p["x"])>=MARGIN for f in fitters.values())
            c["edits"]+=use
            for idx,z in enumerate(p["rollouts"]):
                c["pairs"]+=1
                c["learned"]+=z[3 if use else 0][0]
                c["learned_first" if idx<len(p["rollouts"])//2 else "learned_second"]+=z[3 if use else 0][0]
                for i,k in enumerate(ARMS):
                    c[k]+=z[i][0]
                    c[k+("_first" if idx<len(p["rollouts"])//2 else "_second")]+=z[i][0]
        out[str(int(strict))]=dict(c)
    return out


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    d=Path("docs")
    cat={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    control,graph=[(d/cat[k]["path"]).read_bytes() for k in (core.CONTROL,"graph-imitation")]
    if sha256(control).hexdigest()!=core.PIN:
        raise ValueError("Wrong incumbent")
    report=dict(seed=SEED,boards=BOARDS,tapes=TAPES,cap=CAP,floor=FLOOR,files={},counts={},gate=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),arms=ARMS,
                pins={k:sha256(b).hexdigest() for k,b in dict(champion=control,graph=graph,
                   simulator=Path("simulator.py").read_bytes(),job=Path(__file__).read_bytes()).items()})
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,
                             initargs=(str(d/"runtime"),json.loads(control),graph)) as pool:
        for fold,off in (("fit",0),("hold",2000)):
            jobs=[(SEED+off+i,i%6,p,s) for i in range(BOARDS) for p in range(4) for s in (False,True)]
            rows=list(pool.map(census,jobs,chunksize=3))
            report["files"][fold+"_census"]=core.write_raw(a.output.with_suffix(f".{fold}-census.json.gz"),rows)
            report["counts"][fold]={str(int(s)):dict(
                games=sum(r["position"] is not None for r in rows if r["strict"]==s),
                boards=len({r["seed"] for r in rows if r["strict"]==s and r["position"] is not None}))
                for s in (False,True)}
            picked=schedule(rows,fold)
            print(fold,report["counts"][fold],"selected",len(picked),flush=True)
            if not picked:
                report["decision"]=f"{fold}: insufficient cross-lineup coverage"
                break
            labels=list(pool.map(label,((r,TAPES[fold]) for r in picked),chunksize=1))
            report["files"][fold+"_labels"]=core.write_raw(a.output.with_suffix(f".{fold}-labels.json.gz"),labels)
            if fold=="fit":
                fitters=models(labels)
                path=a.output.with_suffix(".model.json")
                save(path,fitters)
                report["files"]["model"]=sha256(path.read_bytes()).hexdigest()
            report[fold]=metrics(labels,fitters)
            print(fold,report[fold],flush=True)
            if fold=="hold":
                report["gate"]=all(v["edits"]>=6 and v["learned"]>=max(v[k] for k in ARMS)+2 and
                                   v["learned_first"]>=v["anchor_first"] and v["learned_second"]>=v["anchor_second"]
                                   for v in report[fold].values())
                report["decision"]="Advance to full-game policy test" if report["gate"] else "No repeatable learned package advantage"
    save(a.output,report)


if __name__=="__main__":
    main()
