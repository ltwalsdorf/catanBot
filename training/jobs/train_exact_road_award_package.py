"""Test an exact two-road award package versus its first move and natural play."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from simulator import Action,COSTS,covers,longest_road
from planning_certified_finish import advance,initial,score,steps
from planning_v2 import production
from train_expert_disagreement import fit,locked,predict
from train_planning_v2 import save
from train_road_site_package_rank import branch
import train_coverage_first_rank as core

SEED=44147000
BOARDS=120
TAPES={"fit":4,"hold":6}
CAP={"fit":16,"hold":12}
FLOOR=8
KEYS=("seed","order","seat","strict")
ARMS=("anchor","first","package")
POINT=("city","settlement")
MARGIN=.035


def runway(state,p):
    lengths=tuple(longest_road(state.buildings,state.roads,k) for k in range(4))
    return lengths[p]-max(q for k,q in enumerate(lengths) if k!=p)


def plans(v):
    """Paid only: second road must actually cross the exact public award boundary."""
    p=v.seat
    root=initial(v)
    defending=root.road_holder==p
    if defending and runway(root,p)>1:
        return
    if not covers(root.hand,tuple(2*q for q in COSTS["road"])):
        return
    for a in v.actions:
        if a.kind!="road":
            continue
        one=advance(root,p,v.board,a)
        if score(one,p)>=10:
            continue
        # A second edge must matter: no borrowing credit from a first-edge takeover or buffer.
        if one.road_holder==p and (not defending or runway(one,p)>=2):
            continue
        for b in steps(one,p,v.board,bank=False):
            if b.kind!="road":
                continue
            two=advance(one,p,v.board,b)
            if two.road_holder==p and score(two,p)<10 and (not defending or runway(two,p)>=2):
                yield a,b,one,two,defending


def capture(bot,v,a,i):
    p=v.seat
    if (v.phase!="main" or v.offer is not None or not 3<=v.scores[p]<=8 or max(v.scores)>=9
        or a.kind not in ("city","settlement","bank","road","buy","end") or a not in v.actions
        or v.roads.count(p)<3 or not covers(v.hand,tuple(2*q for q in COSTS["road"]))):
        return None
    if any(bot.score(v,m)>=100 for m in v.actions if m.kind in core.KINDS):
        return None
    root=initial(v)
    existing=core.signature(v,a,root)
    if existing[0]>=10:
        return None
    out=[]
    for f,b,one,two,defending in plans(v):
        # Don't compare a package that the certified finish would supersede.
        final_margin=runway(two,p)
        access=core.signature(v,f,root)[2]
        after_points=score(two,p)
        feat=[v.turn/90,v.scores[p]/10,max(v.scores)/10,sum(v.hand)/12,
              float(f==a),float(defending),runway(root,p)/12,runway(one,p)/12,final_margin/12,
              (bot.score(v,f)-bot.score(v,a))/10,
              (after_points-existing[0])/4,
              *[int(a.kind==k) for k in core.KINDS]]
        objective=(final_margin,bot.score(v,f),access,-f.args[0],-b.args[0])
        out.append((objective,dict(step=i,turn=v.turn,moves=[core.packed(j) for j in (a,f,b)],
              defending=defending,first_holder=one.road_holder,second_holder=two.road_holder,
              margins=[runway(root,p),runway(one,p),final_margin],x=feat)))
    return max(out,key=lambda z:z[0])[1] if out else None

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
    a,f,b=[Action(k,tuple(x)) for k,x in p["moves"]]
    mask=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(mask*16,mask*16+n))
    arms=((a,),(f,),(f,b))
    return {**r,"position":{**p,"tapes":tapes,
                   "rollouts":[[branch(s,m,z,r["seat"]) for m in arms] for z in tapes]}}


def models(rows):
    return {k:fit([{"position":{**r["position"],"rollouts":[[z[i],z[2]] for z in r["position"]["rollouts"]]}}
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
                c["learned"]+=z[2 if use else 0][0]
                c["learned_first" if idx<len(p["rollouts"])//2 else "learned_second"]+=z[2 if use else 0][0]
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
    a.output.parent.mkdir(parents=True,exist_ok=True)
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
