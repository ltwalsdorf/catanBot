"""Test transfer from paid-vs-wait outcomes to two legal paid moves."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from simulator import Action
import train_coverage_first_rank as core
from train_expert_disagreement import RIDGE, locked, predict
from train_planning_v2 import save
import train_recent_pooled_economic_rank as prior

FIT_TAPES, HOLD_TAPES = 4, 8
BOARDS = 72
QUOTAS = dict(fit=16, hold=12)
MARGIN = .035
ARMS = ("prior", "fresh", "transfer")
PRIOR_SHA = "cc58cb4e8321dc8e268a1ad533dd82a3868c40bf279eca3aa927d71e21a1e2f9"
PRIOR_PATH = Path("experiments/challengers/354/paired.model.json")


def paid(direction):
    a, b = direction.split(">")
    return a != b and all(k in core.KINDS[:-1] for k in (a, b))


def schedule(census):
    groups = {fold: {d:g for d,g in core.rows_by_direction(rows).items() if paid(d)}
              for fold, rows in census.items()}
    fit = groups["fit"]
    possible = sorted((d for d, g in fit.items()
                       if all(core.distinct_boards(g.get(s, [])) >= 20
                              and core.diversity(g.get(s, [])) >= 2 for s in (False, True))),
                      key=lambda d: (-min(core.distinct_boards(fit[d][s]) for s in (False, True)), d))
    point = next((d for d in possible if {"city","settlement"}.intersection(d.split(">"))), None)
    dirs = ([point] + [d for d in possible if d != point] if point else possible)[:2]
    gate = {"directions": dirs, **{f:core.count(g) for f,g in groups.items()}}
    if len(dirs) < 2:
        return gate, {}
    plan = {}
    for fold, by in groups.items():
        picked, seen = [], set()
        for d in dirs:
            for strict in (False, True):
                q = [r for r in by.get(d,{}).get(strict,[])
                     if (r["seed"],r["seat"],strict) not in seen]
                q.sort(key=lambda r: sha256(f'{d}/{r["seed"]}/{r["seat"]}/{strict}'.encode()).digest())
                boards, seats, orders = Counter(), Counter(), Counter()
                if core.distinct_boards(q) < QUOTAS[fold]:
                    return gate, {}
                for _ in range(QUOTAS[fold]):
                    r = min(q,key=lambda r: (boards[r["seed"]],seats[r["seat"]],orders[r["order"]]))
                    q.remove(r)
                    picked.append(r)
                    seen.add((r["seed"],r["seat"],strict))
                    boards[r["seed"]]+=1
                    seats[r["seat"]]+=1
                    orders[r["order"]]+=1
        plan[fold] = picked
    return gate, plan


def keys(row,n):
    return list(range(((row["seed"]*8+row["seat"]*2+int(row["strict"]))*20000
                       +row["position"]["step"])*32+16,
                      ((row["seed"]*8+row["seat"]*2+int(row["strict"]))*20000
                       +row["position"]["step"])*32+16+n))


def labels(job):
    r,n = job
    p = r["position"]
    sim = core.source(*(r[k] for k in ("seed","order","seat","strict")))
    for i in range(p["step"]+1):
        bot,v = sim.decision()
        certified = locked(bot)
        a = bot.choose(v)
        if i != p["step"]:
            sim.advance(a)
    if (v.seat != r["seat"] or certified or locked(bot)
        or core.capture(bot,v,a,{},i).get(r["direction"]) != p):
        raise ValueError("Exact legal prefix or certificate check failed")
    k,args = p["actions"][1]
    b = Action(k,tuple(args))
    tapes = keys(r,n)
    return {**r,"position":{**p,"tapes":tapes,
              "outcomes":[[prior.branch(sim,m,t,r["seat"]) for m in (a,b)] for t in tapes]}}


def effect(p):
    return np.mean([b[0]-a[0] for a,b in p["outcomes"]])


def fit(rows, anchor):
    p = [r["position"] for r in rows]
    x = np.asarray([r["x"] for r in p])
    y = np.asarray([effect(r) for r in p])
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), .10)
    z = np.column_stack((np.ones(len(x)), (x-center)/scale))
    reg = np.diag([RIDGE/4]+[RIDGE]*x.shape[1])
    def ridge(target):
        w = np.linalg.solve(z.T@z/len(z)+reg,z.T@target/len(z))
        return dict(center=center.tolist(),scale=scale.tolist(),weights=w.tolist())
    return dict(prior=anchor, fresh=ridge(y),
                transfer=ridge(y-np.asarray([predict(anchor,r["x"]) for r in p])))


def score(model, name, x):
    return predict(model[name],x)+(predict(model["prior"],x) if name=="transfer" else 0.)


def metrics(rows, model):
    result = {}
    for strict in (False,True):
        group = [r for r in rows if r["strict"]==strict]
        n, wins, edits = 0, Counter(), Counter()
        errors = Counter()
        halves = [Counter(), Counter()]
        directions = {}
        for r in group:
            p = r["position"]
            s = {k:score(model,k,p["x"]) for k in ARMS}
            choose = {k:int(v>=MARGIN) for k,v in s.items()}
            edits.update(choose)
            edits["disagree"]+=choose["transfer"]!=choose["fresh"]
            for k,v in s.items():
                errors[k]+=float((v-effect(p))**2)
            d = directions.setdefault(r["direction"],Counter())
            for i,pair in enumerate(p["outcomes"]):
                n+=1
                for arm,j in (dict(anchor=0,always=1)|choose).items():
                    w = pair[j][0]
                    wins[arm]+=w
                    halves[int(i>=len(p["outcomes"])//2)][arm]+=w
                    d[arm]+=w
        result["strict" if strict else "ordinary"] = dict(
            menus=len(group),n=n,wins=wins,edits=edits,halves=halves,by_direction=directions,
            mse={k:v/len(group) for k,v in errors.items()})
    return result


def passes(result):
    return all(g["edits"]["transfer"]>=6 and g["edits"]["disagree"]>=4
               and g["wins"]["transfer"]>max(g["wins"][k] for k in ("anchor","fresh","prior","always"))
               and all(h["transfer"]>=max(h["anchor"],h["fresh"]) for h in g["halves"])
               for g in result.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=37447000)
    p.add_argument("--boards",type=int,default=BOARDS)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<1000 or a.boards%6:
        p.error("Use complete order blocks")
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    champ, graph=[(docs/cat[k]["path"]).read_bytes() for k in (prior.CONTROL,"graph-imitation")]
    simhash=sha256(Path("simulator.py").read_bytes()).hexdigest()
    graphhash=sha256(graph).hexdigest()
    if sha256(champ).hexdigest()!=prior.PIN or sha256(Path(core.__file__).read_bytes()).hexdigest()!=prior.FEATURE_SOURCE:
        raise ValueError("Unexpected checkpoint or feature schema")
    anchor=prior.read(PRIOR_PATH,PRIOR_SHA)["pooled"]
    data,old=prior.corpus(simhash,graphhash)
    if anchor!=prior.fit(data,"pooled") or (old | set(range(37347000,37347084))).intersection(
        i for off in (0,2000) for i in range(a.seed+off,a.seed+off+a.boards)):
        raise ValueError("Prior is not fit-only or board bands overlap")
    meta=dict(seed=a.seed,boards=a.boards,graph_sha256=graphhash,simulator_sha256=simhash,
              champion_sha256=prior.PIN,source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
              base=check_output(["git","rev-parse","HEAD"],text=True).strip(), prior_sha256=PRIOR_SHA,
              historical_fit_menus=len(data), margin=MARGIN, fit_tapes=FIT_TAPES,hold_tapes=HOLD_TAPES)
    def raw(suffix,data):
        return core.write_raw(a.output.with_suffix("."+suffix+".json.gz"),data)
    with ProcessPoolExecutor(a.workers,initializer=prior.init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        census={}
        for fold,off in (("fit",0),("hold",2000)):
            jobs=[(a.seed+off+i,i%6,s,b) for i in range(a.boards) for b in (False,True) for s in range(4)]
            census[fold]=[]
            for i,row in enumerate(pool.map(core.census_job,jobs),1):
                census[fold].append(row)
                if i%96==0:
                    print("census",fold,i,flush=True)
        gate,plan=schedule(census)
        report=dict(meta=meta,gate=gate,census_sha256=raw("census",census),plan_sha256=raw("plan",plan),
                    labelled=bool(plan),diagnostic_pass=False)
        print("frozen plan",gate["directions"],{k:len(v) for k,v in plan.items()},flush=True)
        if plan:
            def collect(fold,n):
                out=[]
                for i,row in enumerate(pool.map(labels,((r,n) for r in plan[fold])),1):
                    out.append(row)
                    if i%8==0:
                        print("labels",fold,i,flush=True)
                return out
            fresh=collect("fit",FIT_TAPES)
            model=fit(fresh,anchor)
            m=a.output.with_suffix(".model.json")
            save(m,model)
            f=raw("fit",fresh)
            print("model frozen",sha256(m.read_bytes()).hexdigest(),flush=True)
            held=collect("hold",HOLD_TAPES)
            stats=metrics(held,model)
            report.update(model_sha256=sha256(m.read_bytes()).hexdigest(),
                          fit_sha256=f,hold_sha256=raw("hold",held),hold=stats,
                          diagnostic_pass=passes(stats))
    save(a.output,report)
    print("done",report["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
