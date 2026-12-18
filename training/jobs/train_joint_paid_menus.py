"""Learn coherent action utility on matched three-way paid menus."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from simulator import Action
from train_expert_disagreement import locked, RIDGE
from train_planning_v2 import save
import train_paid_move_transfer as prev

core, common = prev.core, prev.prior
TRIPLES = (("settlement","road","buy"), ("city","bank","buy"))
TAPES = {"fit":4,"hold":8}
QUOTA = {"fit":16,"hold":12}
MARGIN = .035


def schedule(census):
    result, counts = {}, {}
    for fold,batch in census.items():
        result[fold],counts[fold]=[],{}
        used=set()
        for kinds in TRIPLES:
            for strict in (False,True):
                queue=[]
                for r in batch:
                    if r["strict"]!=strict:
                        continue
                    a,b=(r["menus"].get(kinds[0]+">"+k) for k in kinds[1:])
                    if a and b and a["step"]==b["step"] and a["actions"][0]==b["actions"][0]:
                        queue.append({**{k:r[k] for k in ("seed","seat","order","strict")},
                                      "kinds":list(kinds),"position":dict(step=a["step"],turn=a["turn"],
                                      actions=[a["actions"][0],a["actions"][1],b["actions"][1]],x=[a["x"],b["x"]])})
                counts[fold]["/".join(kinds)+"/"+str(strict)]=len({r["seed"] for r in queue})
                queue=[r for r in queue if (r["seed"],r["seat"],strict) not in used]
                queue.sort(key=lambda r:sha256(repr(r).encode()).digest())
                if len({r["seed"] for r in queue})<QUOTA[fold]:
                    return counts,{}
                boards,seats,orders=Counter(),Counter(),Counter()
                for _ in range(QUOTA[fold]):
                    r=min(queue,key=lambda r:(boards[r["seed"]],seats[r["seat"]],orders[r["order"]]))
                    queue.remove(r)
                    used.add((r["seed"],r["seat"],strict))
                    boards[r["seed"]]+=1
                    seats[r["seat"]]+=1
                    orders[r["order"]]+=1
                    result[fold].append(r)
    return counts,result


def label(job):
    row, n = job
    p=row["position"]
    sim=core.source(*(row[k] for k in ("seed","order","seat","strict")))
    for i in range(p["step"]+1):
        bot,v=sim.decision()
        cert=locked(bot)
        a=bot.choose(v)
        if i!=p["step"]:
            sim.advance(a)
    captures=core.capture(bot,v,a,{},i)
    moves=[Action(k,tuple(args)) for k,args in p["actions"]]
    if (v.seat!=row["seat"] or cert or locked(bot) or a!=moves[0]
        or any(captures.get(a.kind+">"+move.kind,{}).get("x")!=x or move not in v.actions
               or captures[a.kind+">"+move.kind]["actions"][1]!=core.packed(move)
               for move,x in zip(moves[1:], p["x"], strict=True))):
        raise ValueError("Replay did not reconstruct all three legal actions")
    keys=prev.keys(row,n)
    return {**row,"position":{**p,"tapes":keys,"outcomes":[
        [common.branch(sim,move,t,row["seat"]) for move in moves] for t in keys]}}


def vector(x):
    # The same anchored public context is used for both alternatives, so
    # score(B)-score(A) composes exactly with score(C)-score(B).
    u=np.asarray(x[5:])
    turn,own,rival,_,hand=x[:5]
    return np.r_[u,u*(rival-own),u*(hand-.5),u*(turn-.35)]


def inputs(position):
    a,b=position["x"]
    return np.asarray([vector(a),vector(b)])


def target(position):
    a,b,c=np.asarray(position["outcomes"])[:,:,0].mean(axis=0)
    return np.asarray([b-a,c-a])


def fit(rows):
    x=np.stack([inputs(r["position"]) for r in rows])
    y=np.stack([target(r["position"]) for r in rows])
    scale=np.maximum(np.sqrt(np.mean(x*x,axis=(0,1))),.10)
    z=x/scale
    def solve(a,b):
        return np.linalg.solve(a.T@a/len(a)+RIDGE*np.eye(a.shape[1]),a.T@b/len(a)).tolist()
    separate=[solve(z[:,i],y[:,i]) for i in range(2)]
    # Keep each menu equally weighted. The third comparison is algebraically
    # dependent, not additional data, and changes the objective only.
    joint=solve(np.stack([z[:,0],z[:,1],z[:,1]-z[:,0]],axis=1).reshape(-1,z.shape[-1]),
                np.column_stack((y,y[:,1]-y[:,0])).reshape(-1))
    return dict(scale=scale.tolist(),separate=separate,joint=joint)


def choose(scores):
    i=int(np.argmax(scores))
    return i+1 if scores[i]>=MARGIN else 0


def metrics(rows, model):
    results={}
    for strict in (False,True):
        wins, edits, oracle=Counter(),Counter(),0
        halves=[Counter(),Counter()]
        by_kind={}
        n=0
        for r in rows:
            if r["strict"]!=strict:
                continue
            p=r["position"]
            z=inputs(p)/model["scale"]
            separate=choose(np.sum(z*np.asarray(model["separate"]),axis=1))
            joint=choose(z@model["joint"])
            edits.update(separate=int(bool(separate)),joint=int(bool(joint)),disagree=int(separate!=joint))
            d=by_kind.setdefault("/".join(r["kinds"]),Counter())
            for i,triple in enumerate(p["outcomes"]):
                n+=1
                oracle+=max(q[0] for q in triple)
                for name,k in (("anchor",0),("separate",separate),("joint",joint)):
                    w=triple[k][0]
                    wins[name]+=w
                    halves[i//4][name]+=w
                    d[name]+=w
        results["strict" if strict else "ordinary"]=dict(n=n,wins=wins,edits=edits,halves=halves,
            by_kind=by_kind,per_tape_oracle=oracle)
    return results


def passes(results):
    return all(g["edits"]["joint"]>=6 and g["edits"]["disagree"]>=4
               and g["wins"]["joint"]>max(g["wins"]["anchor"],g["wins"]["separate"])
               and all(h["joint"]>=max(h["anchor"],h["separate"]) for h in g["halves"])
               for g in results.values())


def main():
    q=ArgumentParser(description=__doc__)
    q.add_argument("--output",required=True,type=Path)
    q.add_argument("--seed",type=int,default=37547000)
    q.add_argument("--boards",type=int,default=72)
    q.add_argument("--workers",type=int,default=7)
    a=q.parse_args()
    if not 0<a.boards<1000 or a.boards%6:
        q.error("Require complete opponent-order blocks")
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_bytes())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (common.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=common.PIN or sha256(Path(core.__file__).read_bytes()).hexdigest()!=common.FEATURE_SOURCE:
        raise ValueError("Unexpected live incumbent or feature schema")
    meta=dict(seed=a.seed,boards=a.boards,champion_sha256=common.PIN,
              graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),tapes=TAPES,
              base=check_output(["git","rev-parse","HEAD"],text=True).strip())
    def raw(k,data):
        return core.write_raw(a.output.with_suffix("."+k+".json.gz"),data)
    with ProcessPoolExecutor(a.workers,initializer=common.init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        census={}
        for fold,off in (("fit",0),("hold",2000)):
            jobs=[(a.seed+off+i,i%6,s,b) for i in range(a.boards) for b in (False,True) for s in range(4)]
            census[fold]=list(pool.map(core.census_job,jobs))
            print("census",fold,len(census[fold]),flush=True)
        counts,plan=schedule(census)
        report=dict(meta=meta,support=counts,census_sha256=raw("census",census),
                    plan_sha256=raw("plan",plan),diagnostic_pass=False)
        print("frozen plan",{k:len(rows) for k,rows in plan.items()},flush=True)
        if plan:
            def collect(k):
                data=[]
                for i,r in enumerate(pool.map(label,((row,TAPES[k]) for row in plan[k])),1):
                    data.append(r)
                    if i%8==0:
                        print(k,i,flush=True)
                return data
            fresh=collect("fit")
            model=fit(fresh)
            report["fit_sha256"]=raw("fit",fresh)
            path=a.output.with_suffix(".model.json")
            save(path,model)
            report["model_sha256"]=sha256(path.read_bytes()).hexdigest()
            print("model frozen",report["model_sha256"],flush=True)
            hold=collect("hold")
            report.update(hold_sha256=raw("hold",hold),hold=metrics(hold,model))
            report["diagnostic_pass"]=passes(report["hold"])
    save(a.output,report)
    print("done",report["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
