"""Fit cross-family move rankers from mixed and mirror full-game outcomes."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from simulator import Action
from train_expert_disagreement import fit, locked, predict
from train_recent_pooled_economic_rank import branch
from train_planning_v2 import save
import train_coverage_first_rank as menus

SEED=42847000
BOARDS={"fit":48,"hold":48}
QUOTA={"fit":14,"hold":12}
TAPES={"fit":4,"hold":6}
GROUPS=[(mirror,strict) for mirror in (False,True) for strict in (False,True)]
KEYS=("seed","order","seat","mirror","strict")
MARGIN=.035


def source(seed,order,seat,mirror,strict):
    c=menus.core
    rivals=("incumbent",)*3 if mirror else menus.standard.ORDERS[order]
    return menus.Simulation(seed,c.seats_for(c._INCUMBENT,seed,seat,rivals,strict),
                            resource_observers=True)


def census(keys):
    sim=source(*keys)
    p=keys[2]
    found={}
    for i in range(20000):
        if sim.game.winner is not None:
            return {**dict(zip(KEYS,keys,strict=True)),"menus":found}
        bot,v=sim.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==p and not guard and not locked(bot):
            found.update(menus.capture(bot,v,a,found,i))
        sim.advance(a)
    raise ValueError("Source game unfinished")


def coverage(rows):
    d={}
    for r in rows:
        group=(r["mirror"],r["strict"])
        for k in r["menus"]:
            d.setdefault(k,{g:set() for g in GROUPS})[group].add(r["seed"])
    return {k:[len(g[z]) for z in GROUPS] for k,g in sorted(d.items())}


def schedule(rows,dirs,n):
    out=[]
    for mirror,strict in GROUPS:
        used=set()
        for d in dirs:
            pool=[r for r in rows if (r["mirror"],r["strict"])==(mirror,strict) and d in r["menus"]]
            c=Counter()
            local=set()
            for _ in range(n):
                q=[r for r in pool if r["seed"] not in local and (r["seed"],r["seat"]) not in used]
                if not q:
                    return []
                def score(r):
                    return (c["s",r["seat"]]+c["o",r["order"]],
                            sha256(f"{d}/{r['seed']}/{r['seat']}".encode()).digest())
                r=min(q,key=score)
                local.add(r["seed"])
                used.add((r["seed"],r["seat"]))
                c.update([("s",r["seat"]),("o",r["order"])])
                out.append({**{k:r[k] for k in KEYS},"direction":d,"position":r["menus"][d]})
    return out


def label(job):
    r,n=job
    p=r["position"]
    s=source(*(r[k] for k in KEYS))
    for i in range(p["step"]+1):
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if i!=p["step"]:
            s.advance(a)
    if v.seat!=r["seat"] or guard or locked(bot) or menus.capture(bot,v,a,{},i).get(r["direction"])!=p:
        raise ValueError("Replayed source differs")
    k,args=p["actions"][1]
    b=Action(k,tuple(args))
    mask=((r["seed"]*4+r["seat"])*4+2*int(r["mirror"])+int(r["strict"]))*20000+i
    tapes=list(range(mask*16,mask*16+n))
    return {**r,"position":{**p,"tapes":tapes,"rollouts":[[branch(s,m,z,r["seat"]) for m in (a,b)]
                                                           for z in tapes]}}


def delta(r):
    z=r["position"]["rollouts"]
    return sum(b[0]-a[0] for a,b in z)/len(z)


def fit_heads(rows):
    """Both specialist heads and the balanced head get the same case budget."""
    dirs=sorted({r["direction"] for r in rows})
    groups=("mixed","mirror")
    out={}
    pooled=[]
    prior={}
    for strict in (False,True):
        for d in dirs:
            matched=[[r for r in rows if r["strict"]==strict and r["direction"]==d and r["mirror"]==mirror]
                     for mirror in (False,True)]
            n=min(map(len,matched))
            if not n or n%2:
                raise ValueError("Equal-budget heads need balanced nonempty even blocks")
            for m,data in enumerate(matched):
                pooled.extend(data[m::2])
            all_rows=matched[0]+matched[1]
            prior[f"{int(strict)}:{d}"]=sum(map(delta,all_rows))/len(all_rows)
    for m,name in enumerate(groups):
        out[name]=fit([r for r in rows if r["mirror"]==bool(m)])
    out["balanced"]=fit(pooled)
    return dict(heads=out,direction_prior=prior)


def metrics(rows,model):
    result={}
    for mirror,strict in GROUPS:
        c=Counter()
        for r in rows:
            if (r["mirror"],r["strict"])!=(mirror,strict):
                continue
            p=r["position"]
            pr=model["direction_prior"][f"{int(strict)}:{r['direction']}"]
            use={"anchor":False,"always":True,"direction":pr>=MARGIN}
            use.update({k:predict(h,p["x"])>=MARGIN for k,h in model["heads"].items()})
            c["mixed_vs_mirror"]+=use["mixed"]!=use["mirror"]
            c["balanced_vs_direction"]+=use["balanced"]!=use["direction"]
            c["positions"]+=1
            c["pairs"]+=len(p["rollouts"])
            for a,b in p["rollouts"]:
                for k,j in use.items():
                    c[k]+=(a,b)[j][0]
            for k,j in use.items():
                c[k+"_edits"]+=j
                half=len(p["rollouts"])//2
                c[k+"_first"]+=sum(pair[j][0] for pair in p["rollouts"][:half])
                c[k+"_second"]+=sum(pair[j][0] for pair in p["rollouts"][half:])
        result[f"{int(mirror)}:{int(strict)}"]=dict(c)
    return result


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    docs=Path("docs")
    cat={x["id"]:x for x in json.loads((docs/"bots.json").read_bytes())}
    anchor,graph=[(docs/cat[k]["path"]).read_bytes() for k in (menus.CONTROL,"graph-imitation")]
    if sha256(anchor).hexdigest()!=menus.PIN:
        raise ValueError("Wrong incumbent")
    report=dict(seed=SEED,boards=BOARDS,quotas=QUOTA,tapes=TAPES,files={},coverage={},
                gate=False,base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins={k:sha256(b).hexdigest() for k,b in dict(champion=anchor,graph=graph,
                     simulator=Path("simulator.py").read_bytes(),job=Path(__file__).read_bytes()).items()})
    with ProcessPoolExecutor(a.workers,initializer=menus.core.init,
                             initargs=(str(docs/"runtime"),json.loads(anchor),graph)) as pool:
        for fold,offset in (("fit",0),("hold",2000)):
            jobs=[(SEED+offset+i,i%6,seat,mirror,strict) for i in range(BOARDS[fold])
                  for seat in range(4) for mirror,strict in GROUPS]
            rows=list(pool.map(census,jobs,chunksize=4))
            report["files"][fold+"_census"]=menus.write_raw(a.output.with_suffix(f".{fold}-census.json.gz"),rows)
            cov=report["coverage"][fold]=coverage(rows)
            if fold=="fit":
                rank=sorted(cov,key=lambda k:(-min(cov[k]),k))
                dirs=[d for d in rank if min(cov[d])>=QUOTA["fit"]][:2]
                report["directions"]=dirs
            chosen=schedule(rows,dirs,QUOTA[fold])
            print(fold,"census",len(rows),"directions",dirs,"scheduled",len(chosen),flush=True)
            if len(dirs)<2 or not chosen:
                report["decision"]=f"{fold} lacked two shared directions with independent matched coverage"
                break
            labeled=list(pool.map(label,((r,TAPES[fold]) for r in chosen),chunksize=1))
            report["files"][fold+"_labels"]=menus.write_raw(a.output.with_suffix(f".{fold}-labels.json.gz"),labeled)
            if fold=="fit":
                model=fit_heads(labeled)
                path=a.output.with_suffix(".model.json")
                save(path,model)
                report["files"]["model"]=sha256(path.read_bytes()).hexdigest()
            report[fold]=metrics(labeled,model)
            print(fold,{g:{k:d[k] for k in ("pairs","anchor","mixed","mirror","balanced")}
                        for g,d in report[fold].items()},flush=True)
            if fold=="hold":
                report["gate"]=all(d["balanced_edits"]>=6 and d["balanced_vs_direction"]>=6 and
                    d["balanced"]>=max(d[k] for k in ("anchor","always","direction","mixed","mirror"))+2 and
                    all(d["balanced_"+h]>=d["anchor_"+h] for h in ("first","second"))
                    for d in report[fold].values())
                report["decision"]="Continue to full-game policy screen" if report["gate"] else "No transferable gain across all four panels"
    save(a.output,report)


if __name__=="__main__":
    main()
