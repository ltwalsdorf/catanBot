"""Compare mean rollout targets with split-stream consistent paired targets."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np
from collect_public_afterstate_menus import census_job, replay, schedule, stable
from train_shared_afterstate_rank import vector
from train_replicated_menu_teacher import run_pool
import train_substitute_counter_rank as c
from train_expert_disagreement import branch

BAND=36247000
BOARDS=36
CAP={"fit":5,"hold":4}
BLOCK=4
RIDGE=.35
MARGIN=.035


def jobs(seed):
    return {k:[(seed+o+i,i%6,s,t) for i in range(BOARDS) for s in range(4) for t in (False,True)]
            for k,o in (("fit",0),("hold",2000))}


def plan(census):
    counts,menus=schedule(census)
    for k,p in menus.items():
        seen=Counter()
        selected=[]
        for r in p:
            key=(r["strict"],r["slot"])
            if seen[key]<CAP[k]:
                selected.append(r)
                seen[key]+=1
        menus[k]=selected
    return counts,menus


def key(r,stream,i):
    return int(stable("consistent-pair-v1",r["seed"],r["seat"],r["strict"],r["step"],stream,i)[:15],16)


def label(task):
    r,fold=task
    s,p=replay(r)
    moves=[c.Action(*c.freeze(a["move"])) for a in p["actions"]]
    memo=c.memory(s)
    keys=[[key(r,fold+"-"+tag,j) for j in range(BLOCK)] for tag in ("a","b")]
    return {**r,"position":p,"keys":keys,"outcomes":[
        [[branch(s,memo,a,k,r["seat"]) for a in moves] for k in tape] for tape in keys]}


def targets(row):
    y=np.asarray(row["outcomes"])[:,:,:,0]
    delta=(y[:,:,1:]-y[:,:,:1]).mean(axis=1)
    a,b=delta
    mean=(a+b)/2
    consistent=np.where(a*b>0,np.sign(a)*np.minimum(abs(a),abs(b)),0.)
    return mean,consistent,delta


def fit(rows):
    entries=[]
    target=[]
    weights=[]
    n=Counter((r["strict"],r["slot"]) for r in rows)
    for r in rows:
        p=r["position"]["actions"]
        mean,consistent,_=targets(r)
        for i,(u,v) in enumerate(zip(mean,consistent,strict=True),1):
            entries.append(vector(p[i],p[0],False))
            target.append((u,v))
            weights.append(1/(len(mean)*n[r["strict"],r["slot"]]))
    z=np.asarray(entries)
    y=np.asarray(target)
    w=np.asarray(weights)
    w/=w.sum()
    spread=np.maximum(.08,np.sqrt(np.average(z*z,axis=0,weights=w)))
    z=z/spread
    result=np.linalg.solve((z*w[:,None]).T@z+RIDGE*np.eye(z.shape[1]),z.T@(w[:,None]*y))
    return {k:dict(scale=spread.tolist(),weights=result[:,i].tolist()) for i,k in enumerate(("mean","consistent"))}


def choose(p,m):
    a,*alts=p["actions"]
    scores=(np.array([vector(b,a,False) for b in alts])/m["scale"])@np.array(m["weights"])
    j=int(np.argmax(scores))
    return j+1 if scores[j]>=MARGIN else 0


def stats(rows,models):
    results={}
    for r in rows:
        g=results.setdefault(str(r["strict"]).lower(),
             dict(pairs=0,positive_agreement=0,negative_agreement=0,opposed=0,weak_or_tied=0,
                  arms={k:Counter() for k in ("incumbent",*models)}))
        _,target,blocks=targets(r)
        a,b=blocks
        g["pairs"]+=len(target)
        g["positive_agreement"]+=int(sum(target>0))
        g["negative_agreement"]+=int(sum(target<0))
        g["opposed"]+=int(sum(a*b<0))
        g["weak_or_tied"]+=int(sum(a*b==0))
        votes={"incumbent":0,**{k:choose(r["position"],m) for k,m in models.items()}}
        for k,i in votes.items():
            o=g["arms"][k]
            o["menus"]+=1
            o["edits"]+=i!=0
            for j,tape in enumerate(r["outcomes"]):
                o["wins_"+str(j+1)]+=sum(x[i][0] for x in tape)
                o["wins"]+=sum(x[i][0] for x in tape)
                o["tapes"]+=len(tape)
    return results


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=BAND)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    champ=(docs/cat[c.CONTROL]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=c.PIN:
        raise ValueError("Wrong incumbent")
    j=jobs(a.seed)
    meta=dict(seed=a.seed,base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
              champion=c.PIN,graph=sha256(graph).hexdigest(),source=sha256(Path(__file__).read_bytes()).hexdigest(),
              simulator=sha256(Path("simulator.py").read_bytes()).hexdigest(),schedule=stable(j),
              tapes=2*BLOCK,cap=CAP,ridge=RIDGE,margin=MARGIN)
    labels={}
    hashes={}
    with ProcessPoolExecutor(a.workers,initializer=c.init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        census={k:run_pool(pool,census_job,p,k+" census") for k,p in j.items()}
        counts,planned=plan(census)
        for k,d in (("census",census),("plan",planned)):
            hashes[k]=c.write_raw(a.output.with_suffix(f".{k}.json.gz"),d)
        print("frozen plan",{k:len(v) for k,v in planned.items()},flush=True)
        for k in ("fit","hold"):
            labels[k]=run_pool(pool,label,[(r,k) for r in planned[k]],k)
            hashes[k]=c.write_raw(a.output.with_suffix(f".{k}.json.gz"),labels[k])
            if k=="fit":
                models=fit(labels[k])
                f=a.output.with_suffix(".model.json")
                c.save(f,models)
                hashes["model"]=sha256(f.read_bytes()).hexdigest()
                print("model frozen",hashes["model"],flush=True)
    held=stats(labels["hold"],models)
    def passes(g):
        s=g["arms"]
        r=s["consistent"]
        return (r["edits"]>=6 and all(r["wins_"+h]>=s["incumbent"]["wins_"+h] for h in ("1","2")) and
                r["wins"]-max(s[k]["wins"] for k in ("incumbent","mean"))>=.015*r["tapes"])
    report=dict(meta=meta,hashes=hashes,counts=counts,positions={k:len(v) for k,v in planned.items()},
                branches=2*BLOCK*sum(len(r["position"]["actions"]) for z in labels.values() for r in z),
                fit=stats(labels["fit"],models),held=held,diagnostic_pass=all(passes(g) for g in held.values()))
    c.save(a.output,report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
