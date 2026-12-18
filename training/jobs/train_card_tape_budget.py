"""Trade off position breadth and per-position tape depth under equal fit cost."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output


import train_mature_card_opportunity as t
from train_expert_disagreement import predict
from train_planning_v2 import save

CAP={"fit":18,"hold":10}
DEEP_PER_CELL=6
THIN,DEEP,HELD=4,12,8
ARMS=("breadth","depth","prefix")
FEATURES="base"


def schedule(data):
    plan={}
    for fold,rows in data.items():
        used=set()
        plan[fold]=[]
        for d in t.DIRS:
            for strict in (False,True):
                q=[{**{k:r[k] for k in ("seed","seat","order","strict")},"position":m}
                   for r in rows if r["strict"]==strict for m in r["menus"] if m["key"]==d
                   and (r["seed"],r["seat"],strict) not in used]
                q.sort(key=lambda r:sha256(repr(r).encode()).digest())
                boards,seats,orders,cards=Counter(),Counter(),Counter(),Counter()
                if len({r["seed"] for r in q})<CAP[fold]:
                    return {}
                for j in range(CAP[fold]):
                    r=min(q,key=lambda x:(boards[x["seed"]],cards[x["position"]["card"]],
                                          seats[x["seat"]],orders[x["order"]]))
                    key=(r["seed"],r["seat"],strict)
                    q=[x for x in q if (x["seed"],x["seat"],strict)!=key]
                    used.add(key)
                    plan[fold].append({**r,"deep":fold=="fit" and j<DEEP_PER_CELL})
                    boards[r["seed"]]+=1
                    seats[r["seat"]]+=1
                    orders[r["order"]]+=1
                    cards[r["position"]["card"]]+=1
                    if fold=="fit" and j==DEEP_PER_CELL-1 and len(cards)<2:
                        return {}
                if len(cards)<2:
                    return {}
    return plan


def collect_one(job):
    fold,r=job
    return t.label((r,HELD if fold=="hold" else DEEP if r["deep"] else THIN))


def views(rows):
    def truncate(r,n):
        q=r["position"]
        return {**r,"position":{**q,"tapes":q["tapes"][:n],"outcomes":q["outcomes"][:n]}}
    nested=[r for r in rows if r["deep"]]
    return dict(breadth=[truncate(r,THIN) for r in rows],
                depth=nested,prefix=[truncate(r,THIN) for r in nested])


def fit(rows):
    return {k:t.fit(batch)[FEATURES] for k,batch in views(rows).items()}


def metrics(rows,models):
    out={}
    for strict in (False,True):
        n,menus=0,0
        edits,wins,mse=Counter(),Counter(),Counter()
        halves=[Counter(),Counter()]
        for r in rows:
            if r["strict"]!=strict:
                continue
            menus+=1
            q=r["position"]
            y=float(t.p.effect(q))
            pred={k:predict(models[k],t.features(q,FEATURES)) for k in ARMS}
            use={k:int(v>=t.MARGIN) for k,v in pred.items()}
            mse.update({k:(v-y)**2 for k,v in pred.items()})
            edits.update(use)
            edits["disagree"]+=use["breadth"]!=use["depth"]
            for i,pair in enumerate(q["outcomes"]):
                n+=1
                for k,j in (dict(anchor=0,always=1)|use).items():
                    w=pair[j][0]
                    wins[k]+=w
                    halves[i//(HELD//2)][k]+=w
        out["strict" if strict else "ordinary"]=dict(
            n=n,wins=wins,edits=edits,halves=halves,mse={k:v/menus for k,v in mse.items()})
    return out


def passes(result,arm):
    other="breadth" if arm=="depth" else "depth"
    return all(g["edits"][arm]>=5 and g["edits"]["disagree"]>=4
               and g["wins"][arm]>max(g["wins"][k] for k in ("anchor",other))
               and g["mse"][arm]<g["mse"][other]
               and all(h[arm]>=h["anchor"] for h in g["halves"]) for g in result.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=37947000)
    p.add_argument("--boards",type=int,default=84)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<1000 or a.boards%6:
        p.error("Use complete opponent-order blocks")
    docs=Path("docs")
    cat={j["id"]:j for j in json.loads((docs/"bots.json").read_bytes())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (t.p.prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=t.p.prior.PIN:
        raise ValueError("Wrong incumbent")
    meta=dict(seed=a.seed,boards=a.boards,champion_sha256=t.p.prior.PIN,
              graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
              mature_source_sha256=sha256(Path(t.__file__).read_bytes()).hexdigest(),
              base=check_output(["git","rev-parse","HEAD"],text=True).strip())
    def raw(k,data):
        return t.p.core.write_raw(a.output.with_suffix("."+k+".json.gz"),data)
    with ProcessPoolExecutor(a.workers,initializer=t.p.prior.init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        census={}
        for f,off in (("fit",0),("hold",2000)):
            census[f]=list(pool.map(t.census,((a.seed+i+off,i%6,s,b) for i in range(a.boards)
                                               for s in range(4) for b in (False,True))))
            print("census",f,len(census[f]),flush=True)
        plan=schedule(census)
        r=dict(meta=meta,census_sha256=raw("census",census),plan_sha256=raw("plan",plan),diagnostic_pass=[])
        print("plan frozen",{k:len(v) for k,v in plan.items()},flush=True)
        if plan:
            def collect(k):
                rows=[]
                for i,q in enumerate(pool.map(collect_one,((k,row) for row in plan[k])),1):
                    rows.append(q)
                    if i%8==0:
                        print(k,i,flush=True)
                return rows
            fresh=collect("fit")
            heads=fit(fresh)
            budgets={k:sum(len(row["position"]["tapes"]) for row in v) for k,v in views(fresh).items()}
            if budgets["breadth"]!=budgets["depth"]:
                raise ValueError("Unequal budget")
            m=a.output.with_suffix(".model.json")
            save(m,heads)
            r.update(fit_sha256=raw("fit",fresh),model_sha256=sha256(m.read_bytes()).hexdigest(),fit_tapes=budgets)
            print("model frozen",r["model_sha256"],flush=True)
            held=collect("hold")
            stats=metrics(held,heads)
            r.update(hold_sha256=raw("hold",held),hold=stats,
                     diagnostic_pass=[k for k in ("breadth","depth") if passes(stats,k)])
    save(a.output,r)
    print("done",r["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
