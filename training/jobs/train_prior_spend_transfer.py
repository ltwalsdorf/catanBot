"""Learn cross-family ranking after a single randomized prior paid move."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import train_coverage_first_rank as core
import train_expert_disagreement as rank
import train_substitute_counter_rank as c

BAND=35947000
BOARDS=72
TAPES=4
CAP={"fit":12,"hold":8}
PAID={"road","city","settlement","buy","bank"}
FLOOR={"fit":8,"hold":5}


def schedule(seed):
    return {k:[(seed+o+i,i%6,s,t,p) for i in range(BOARDS) for s in range(4)
               for t in (False,True) for p in (False,True)] for k,o in (("fit",0),("hold",2000))}


def explore(bot,v,a,job,i):
    if a.kind not in PAID or v.phase!="main" or v.offer is not None:
        return None
    alternatives={}
    for b in v.actions:
        if b.kind not in PAID or b.kind==a.kind:
            continue
        q=bot.score(v,b)
        if q>=100:
            return None
        row=(q,b.args,b)
        if b.kind not in alternatives or row[:2]>alternatives[b.kind][:2]:
            alternatives[b.kind]=row
    if not alternatives or bot.score(v,a)>=100:
        return None
    options=[alternatives[k][2] for k in sorted(alternatives)]
    token=int(c.stable("prior-spend-v1",job[:4],i)[:16],16)
    b=options[token%len(options)]
    return b,dict(step=i,turn=v.turn,anchor=core.packed(a),sampled=core.packed(b),
                  options=[core.packed(x) for x in options],denominator=len(options),token=token)


def trajectory(job, target=None):
    s=core.source(*job[:4])
    seat=job[2]
    # Preassign the first eligible trigger window independently of source outcomes.
    start=(8,12,16,20)[int(c.stable("window",job[:4])[:8],16)%4]
    prefix=None
    menus={}
    for i in range(20000):
        if s.game.winner is not None or (prefix is not None and s.game.turn>prefix["turn"]+4):
            return dict(job=job,prefix=prefix,menus=menus)
        b,v=s.decision()
        guard=c.locked(b)
        a=b.choose(v)
        if v.seat==seat and not guard and not c.locked(b):
            if prefix is None and v.turn>=start:
                override=explore(b,v,a,job,i)
                if override:
                    b_action,prefix=override
                    if job[4]:
                        a=b_action
            elif prefix and v.turn==prefix["turn"]+4 and v.phase=="main" and v.offer is None:
                rows=core.capture(b,v,a,{},i)
                rows={k:z for k,z in rows.items() if all(act[0] in PAID for act in z["actions"])}
                for k,m in rows.items():
                    if target is not None and (m["step"],k)==(target["step"],target["direction"]):
                        if c.stable(m)!=target["digest"] or c.stable(prefix)!=target["prefix_digest"]:
                            raise ValueError("Unplanned state")
                        return s,m
                    tok=c.stable(job,i,k)
                    if k not in menus or menus[k]["token"]>tok:
                        menus[k]=dict(step=i,token=tok,digest=c.stable(m))
        s.advance(a)
    raise ValueError("Unfinished source")


def select(folds):
    # Use only directions supported independently in both prefixes and regimes.
    volume={}
    for k,r in folds.items():
        volume[k]=Counter((z["job"][3],z["job"][4],d) for z in r for d in z["menus"])
    directions=sorted({g[2] for g in volume["fit"]},key=lambda d:(
        -min(volume["fit"][b,p,d] for b in (False,True) for p in (False,True)),d))
    directions=[d for d in directions if all(vol[b,p,d]>=FLOOR[k]
                for k,vol in volume.items() for b in (False,True) for p in (False,True))][:2]
    plans={}
    for k,r in folds.items():
        chosen=[]
        used=set()
        for strict in (False,True):
            for d in directions:
                available=[[x for x in r if x["job"][3]==strict and x["job"][4]==p and d in x["menus"]
                            and tuple(x["job"]) not in used] for p in (False,True)]
                for _ in range(min(CAP[k],*map(len,available))):
                    established=[x for x in chosen if x["job"][3]==strict and x["direction"]==d]
                    a=min(available[0],key=lambda x:(sum(z["job"][0]==x["job"][0] for z in established),
                                                      x["menus"][d]["token"]))
                    alt=min(available[1],key=lambda x:(x["job"][:4]!=a["job"][:4],
                         x["job"][0]!=a["job"][0],x["job"][2]!=a["job"][2],
                         sum(z["job"][0]==x["job"][0] for z in established),x["menus"][d]["token"]))
                    for pool,z in zip(available,(a,alt)):
                        pool.remove(z)
                        used.add(tuple(z["job"]))
                        chosen.append(dict(job=z["job"],direction=d,prefix_digest=c.stable(z["prefix"]),**z["menus"][d]))
        plans[k]=chosen
    enough=bool(directions) and all(sum(z["job"][3]==b and z["job"][4]==p for z in plan)>=FLOOR[k]
         for k,plan in plans.items() for b in (False,True) for p in (False,True))
    return plans,directions,enough


def label(r):
    result=trajectory(tuple(r["job"]),r)
    if not isinstance(result,tuple):
        raise ValueError("Missing planned menu")
    s,m=result
    actions=[c.Action(*c.freeze(v)) for v in m["actions"]]
    for a in actions:
        s.game.validate(a)
    keys=[int(c.stable("prior-spend-outcomes-v1",r["job"],r["step"],i)[:15],16) for i in range(TAPES)]
    memo=c.memory(s)
    return dict(row=r,position=dict(**m,rollouts=[[rank.branch(s,memo,a,k,r["job"][2]) for a in actions] for k in keys]),keys=keys)


def fit(rows):
    return dict(pooled=rank.fit(rows),control=rank.fit([x for x in rows if not x["row"]["job"][4]]),
                exploratory=rank.fit([x for x in rows if x["row"]["job"][4]]))


def choose(x,models):
    v={k:rank.predict(m,x) for k,m in models.items()}
    return dict(incumbent=0,always=1,control=int(v["control"]>=.035),pooled=int(v["pooled"]>=.035),
                agreement=int(min(v["control"],v["exploratory"])>=.035))


def measure(rows,models):
    cells={}
    for r in rows:
        grp=":".join(str(x).lower() for x in r["row"]["job"][3:])
        m=r["position"]
        votes=choose(m["x"],models)
        g=cells.setdefault(grp,{k:Counter() for k in votes})
        for k,i in votes.items():
            g[k]["menus"]+=1
            g[k]["edits"]+=i
            g[k]["tapes"]+=len(m["rollouts"])
            g[k]["wins"]+=sum(t[i][0] for t in m["rollouts"])
    return cells


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--seed",type=int,default=BAND)
    a=p.parse_args()
    docs=Path("docs")
    cat={x["id"]:x for x in json.loads((docs/"bots.json").read_text())}
    cb=(docs/cat[c.CONTROL]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(cb).hexdigest()!=c.PIN:
        raise ValueError("Wrong incumbent")
    jobs=schedule(a.seed)
    meta=dict(seed=a.seed,base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
              champion=c.PIN,graph=sha256(graph).hexdigest(),source=sha256(Path(__file__).read_bytes()).hexdigest(),
              simulator=sha256(Path("simulator.py").read_bytes()).hexdigest(),schedule=c.stable(jobs),
              features=core.FEATURES,tapes=TAPES)
    raw,labels,hashes,models={},{},{},{}
    with ProcessPoolExecutor(a.workers,initializer=c.init,initargs=(str(docs/"runtime"),json.loads(cb),graph)) as pool:
        for k,j in jobs.items():
            raw[k]=[]
            for i,r in enumerate(pool.map(trajectory,j,chunksize=2),1):
                raw[k].append(r)
                if i%96==0:
                    print(k,"census",i,len(j),flush=True)
        plans,directions,enough=select(raw)
        for k,v in (("census",raw),("plan",plans)):
            hashes[k]=c.write_raw(a.output.with_suffix(f".{k}.json.gz"),v)
        print("frozen support",directions,{k:len(v) for k,v in plans.items()},enough,flush=True)
        if enough:
            for k in ("fit","hold"):
                labels[k]=[]
                for i,r in enumerate(pool.map(label,plans[k]),1):
                    labels[k].append(r)
                    if i%16==0:
                        print(k,"labels",i,len(plans[k]),flush=True)
                hashes[k]=c.write_raw(a.output.with_suffix(f".{k}.json.gz"),labels[k])
                if k=="fit":
                    models=fit(labels[k])
                    f=a.output.with_suffix(".model.json")
                    c.save(f,models)
                    hashes["model"]=sha256(f.read_bytes()).hexdigest()
                    print("model frozen",hashes["model"],flush=True)
    results=measure(labels.get("hold",[]),models)
    passed=enough and all(g["agreement"]["edits"]>=3 and
                          g["agreement"]["wins"]-max(g[k]["wins"] for k in ("incumbent","pooled","control"))
                          >=.015*g["agreement"]["tapes"] for g in results.values())
    report=dict(meta=meta,hashes=hashes,counts={k:len(v) for k,v in plans.items()},
                supported=enough,directions=directions,held=results,diagnostic_pass=passed,
                branches=2*TAPES*sum(map(len,labels.values())))
    c.save(a.output,report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
