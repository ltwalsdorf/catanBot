"""Test robust joint preferences on identical three-move prefixes and crossed trade futures."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from simulator import Action
import train_joint_paid_menus as joint
import train_crossed_trade_future_rank as cross
from train_expert_disagreement import locked
from train_planning_v2 import save

TAPES={"fit":4,"hold":6}
QUOTA={"fit":12,"hold":8}
TAILS=cross.TAILS


def schedule(census):
    support,plan=joint.schedule(census)
    result={}
    for fold,rows in plan.items():
        used=Counter()
        result[fold]=[]
        for r in rows:
            k=(tuple(r["kinds"]),r["strict"])
            if used[k]<QUOTA[fold]:
                result[fold].append(r)
                used[k]+=1
    return support,result


def labelled(job):
    r,n=job
    p=r["position"]
    sim=joint.core.source(*(r[k] for k in ("seed","order","seat","strict")))
    for i in range(p["step"]+1):
        bot,v=sim.decision()
        certified=locked(bot)
        a=bot.choose(v)
        if i!=p["step"]:
            sim.advance(a)
    seen=joint.core.capture(bot,v,a,{},i)
    moves=[Action(k,tuple(args)) for k,args in p["actions"]]
    if (v.seat!=r["seat"] or certified or locked(bot) or a!=moves[0]
        or any(m not in v.actions or seen.get(a.kind+">"+m.kind,{}).get("x")!=x
               or seen[a.kind+">"+m.kind]["actions"][1]!=joint.core.packed(m)
               for m,x in zip(moves[1:],p["x"],strict=True))):
        raise ValueError("Legal menu did not replay")
    keys=joint.prev.keys(r,n)
    y={t:[[cross.branch(sim,m,k,r["seat"],t,r["strict"]) for m in moves] for k in keys] for t in TAILS}
    return {**r,"position":{**p,"tapes":keys,"tails":y}}


def fit(rows):
    heads={}
    for t in TAILS:
        model=joint.fit([{**r,"position":{**r["position"],"outcomes":r["position"]["tails"][t]}}
                         for r in rows])
        heads[t]=dict(scale=model["scale"],joint=model["joint"])
    return heads


def choose(p,heads):
    x=joint.inputs(p)
    y=np.stack([(x/heads[t]["scale"])@heads[t]["joint"] for t in TAILS])
    return dict(anchor=0,mean=joint.choose(np.mean(y,axis=0)),robust=joint.choose(np.min(y,axis=0)))


def preferred(mean):
    return int(np.argmax(mean))


def metrics(rows,model):
    result={}
    for strict in (False,True):
        label="strict" if strict else "ordinary"
        edits=Counter(mean=0,robust=0,disagree=0)
        change=Counter(tapes=0,strict_veto_tapes=0,different_win_vector=0,changed_best_action=0,
                       changed_empirical_menu_preference=0,menus=0)
        cells={t:[Counter(n=0,anchor=0,mean=0,robust=0) for _ in range(2)] for t in TAILS}
        for r in rows:
            if r["strict"]!=strict:
                continue
            p=r["position"]
            decisions=choose(p,model)
            edits.update(mean=decisions["mean"]!=0,robust=decisions["robust"]!=0,
                         disagree=decisions["mean"]!=decisions["robust"])
            by=[p["tails"][t] for t in TAILS]
            mean=[np.asarray(y)[:,:,0].mean(axis=0) for y in by]
            change.update(menus=1,changed_empirical_menu_preference=preferred(mean[0])!=preferred(mean[1]))
            for a,b in zip(*by,strict=True):
                aw,bw=([q[0] for q in v] for v in (a,b))
                change.update(tapes=1,strict_veto_tapes=any(q[2] for q in b),
                              different_win_vector=aw!=bw,changed_best_action=preferred(aw)!=preferred(bw))
            for t,y in zip(TAILS,by,strict=True):
                for i,trip in enumerate(y):
                    h=cells[t][int(i>=len(y)//2)]
                    h["n"]+=1
                    for arm,j in decisions.items():
                        h[arm]+=trip[j][0]
        result[label]=dict(edits=edits,crossing=change,halves=cells)
    return result


def passes(metrics):
    return all(g["edits"]["robust"]>=4 and g["edits"]["disagree"]>=3
               and g["crossing"]["changed_empirical_menu_preference"]>=3
               and all(sum(h["robust"] for h in v)>max(sum(h[k] for h in v) for k in ("anchor","mean"))
                       and all(h["robust"]>=h["anchor"] for h in v) for v in g["halves"].values())
               for g in metrics.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seed",type=int,default=37647000)
    p.add_argument("--boards",type=int,default=72)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<1000 or a.boards%6:
        p.error("Require full order blocks")
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_bytes())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (cross.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=cross.PIN or sha256(Path(joint.core.__file__).read_bytes()).hexdigest()!=joint.common.FEATURE_SOURCE:
        raise ValueError("Unexpected incumbent or features")
    meta=dict(seed=a.seed,boards=a.boards,champion_sha256=cross.PIN,graph_sha256=sha256(graph).hexdigest(),
              simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
              cross_source_sha256=sha256(Path(cross.__file__).read_bytes()).hexdigest(),
              joint_source_sha256=sha256(Path(joint.__file__).read_bytes()).hexdigest(),
              base=check_output(["git","rev-parse","HEAD"],text=True).strip())
    def raw(k,data):
        return joint.core.write_raw(a.output.with_suffix("."+k+".json.gz"),data)
    with ProcessPoolExecutor(a.workers,initializer=cross.init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        census={}
        for fold,off in (("fit",0),("hold",2000)):
            jobs=[(a.seed+off+i,i%6,s,b) for i in range(a.boards) for b in (False,True) for s in range(4)]
            census[fold]=list(pool.map(joint.core.census_job,jobs))
            print("census",fold,len(census[fold]),flush=True)
        support,plan=schedule(census)
        report=dict(meta=meta,support=support,census_sha256=raw("census",census),
                    plan_sha256=raw("plan",plan),diagnostic_pass=False)
        print("plan frozen",{k:len(rows) for k,rows in plan.items()},flush=True)
        if plan:
            def collect(k):
                out=[]
                for i,row in enumerate(pool.map(labelled,((r,TAPES[k]) for r in plan[k])),1):
                    out.append(row)
                    if i%8==0:
                        print(k,i,flush=True)
                return out
            fresh=collect("fit")
            heads=fit(fresh)
            mp=a.output.with_suffix(".model.json")
            save(mp,heads)
            report.update(fit_sha256=raw("fit",fresh),model_sha256=sha256(mp.read_bytes()).hexdigest())
            print("model frozen",report["model_sha256"],flush=True)
            hold=collect("hold")
            stats=metrics(hold,heads)
            report.update(hold_sha256=raw("hold",hold),hold=stats,diagnostic_pass=passes(stats))
    save(a.output,report)
    print("done",report["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
