"""Compare missed legal move windows to matched first-window opportunities."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from collect_search_teacher import init
from collect_public_afterstate_menus import family,stable
from fit_dense_value import CONTROL,PIN
from train_expert_disagreement import fit,locked,predict,TAPES
from train_planning_v2 import save
import train_coverage_first_rank as core
import train_standing_move_rank as s

PATHS=("first","runner","later")
CAP={"fit":12,"hold":8}
FLOOR={"fit":8,"hold":6}
MARGIN=.035


def route(p,empty):
    if p["runner_up"]:
        return "runner"
    if p["ordinal"]==1:
        return "first"
    if empty is not None:
        return "later"
    return None


def catalog(p,d,empty):
    pathway=route(p,empty)
    if pathway is None:
        return None
    # Match standing band, proposal objective and exact ordered move types.
    a,b=(q[0] for q in p["actions"])
    cell=f"{d}:{a}>{b}"
    return dict(p,pathway=pathway,empty_first=empty,band_objective=d,cell=cell)


def census_job(args):
    seed,order,seat,strict=args
    sim=core.source(*args)
    slots={}; seen=Counter(); empty={}
    for i in range(20000):
        if sim.game.winner is not None:
            return dict(seed=seed,order=order,seat=seat,strict=strict,slots=slots)
        bot,v=sim.decision(); prior=locked(bot); a=bot.choose(v)
        if v.seat==seat and not prior and not locked(bot) and s.qualify(v,a):
            seen[v.turn]+=1
            q,_=s.capture(bot,v,a,i,seen[v.turn])
            if seen[v.turn]==1 and not q: empty[v.turn]=i
            for d,p in q.items():
                p=catalog(p,d,empty.get(v.turn))
                if p is None: continue
                slot=p["pathway"]+"|"+p["cell"]
                if slot not in slots or stable(*args,slot,i)<stable(*args,slot,slots[slot]["step"]):
                    slots[slot]=p
        sim.advance(a)
    raise ValueError("Source did not reach a winner")


def buckets(rows):
    d=defaultdict(list)
    for r in rows:
        for slot,p in r["slots"].items():
            d[(r["strict"],p["pathway"],p["cell"])].append(
                {k:r[k] for k in ("seed","order","seat","strict")}|{"position":p})
    return d


def schedule(census):
    pool={f:buckets(rows) for f,rows in census.items()}
    fit=pool["fit"]
    report={"counts":{},"fit_blocks":{},"pairs":{}}
    selected={}
    for f,groups in pool.items():
        report["counts"][f]={}
        for strict in (False,True):
            report["counts"][f][str(strict)]={k:len({(r["seed"],r["seat"])
                for (b,p,c),rows in groups.items() if b==strict and p==k for r in rows}) for k in PATHS}
    # Compare each rescued pathway separately, with first-window controls matched to
    # exactly the same pre-label standing/objective/ordered-action blocks in each regime.
    for rescue in ("runner","later"):
        cells={strict:sorted({c for b,p,c in fit if strict==b and p==rescue and (b,"first",c) in fit})
               for strict in (False,True)}
        report["fit_blocks"][rescue]={str(b):v for b,v in cells.items()}
        report["pairs"][rescue]={}
        sub={}
        for f,groups in pool.items():
            out=[]
            report["pairs"][rescue][f]={}
            for strict,options in cells.items():
                use=set(); bycell=Counter()
                lim=CAP[f]
                for _ in range(lim):
                    for c in options:
                        if lim<=0: break
                        def queue(path):
                            return sorted([r for r in groups[(strict,path,c)]
                                if (r["seed"],r["seat"]) not in use],key=lambda r:stable(f,rescue,c,path,r["seed"],r["seat"]))
                        a,b=queue("first"),queue(rescue)
                        pair=next(((x,y) for x in a for y in b if x["seed"]!=y["seed"]),None)
                        if pair:
                            for row in pair:
                                use.add((row["seed"],row["seat"]))
                                out.append(row)
                            bycell[c]+=1
                            lim-=1
                report["pairs"][rescue][f][str(strict)]=dict(bycell)
            sub[f]=out
        if all(sum(report["pairs"][rescue][f][str(b)].values())>=FLOOR[f]
               for f in pool for b in (False,True)):
            selected[rescue]=sub
    return report,selected


def label(r):
    sim=core.source(*(r[k] for k in ("seed","order","seat","strict")))
    p=r["position"]; seen=Counter(); empty={}
    for i in range(p["step"]+1):
        bot,v=sim.decision(); prior=locked(bot); a=bot.choose(v)
        if v.seat==r["seat"] and not prior and not locked(bot) and s.qualify(v,a):
            seen[v.turn]+=1
            q,_=s.capture(bot,v,a,i,seen[v.turn])
            if seen[v.turn]==1 and not q: empty[v.turn]=i
        else:
            q={}
        if i<p["step"]: sim.advance(a)
    d=p["band_objective"]
    if d not in q or p!=catalog(q[d],d,empty.get(v.turn)):
        raise ValueError("Selected window chronology did not replay")
    base={k:r[k] for k in ("seed","order","seat","strict")}
    original=s.label(dict(**base,direction=d,position=q[d]))
    return {**r,"position":{**p,"tapes":original["position"]["tapes"],
                             "rollouts":original["position"]["rollouts"]}}


def vector(p,context):
    return p["x"]+(p["extra"]+[p["ordinal"]/10,int(p["pathway"]=="runner"),
                              int(p["pathway"]=="later")] if context else [])


def model(rows,context):
    return fit([{**r,"position":{**r["position"],"x":vector(r["position"],context)}} for r in rows])


def metrics(rows,models):
    results={}
    for name,strict in (("ordinary",False),("strict",True)):
        results[name]={}
        for path in PATHS:
            h=[Counter(n=0,incumbent=0,always=0,compact=0,context=0) for _ in range(2)]
            edits=Counter(compact=0,context=0)
            for r in rows:
                p=r["position"]
                if r["strict"]!=strict or p["pathway"]!=path: continue
                picks={k:int(predict(m,vector(p,k=="context"))>=MARGIN) for k,m in models.items()}
                edits.update(picks)
                for i,q in enumerate(p["rollouts"]):
                    t=h[int(i>=TAPES//2)]
                    t["n"]+=1
                    t["incumbent"]+=q[0][0]
                    t["always"]+=q[1][0]
                    for k,v in picks.items(): t[k]+=q[v][0]
            if h[0]["n"]:
                results[name][path]=dict(edits=dict(edits),halves=[dict(q) for q in h])
    return results


def ready(results):
    return any(all(groups[k]["edits"]["context"]>=4 and
        all(t["context"]>t["incumbent"] and t["context"]>=t["compact"] for t in groups[k]["halves"])
        for groups in value.values()) for k,value in results.items())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=34447000)
    p.add_argument("--boards",type=int,default=60)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<1000 or a.boards%6: p.error("Use complete opponent-order blocks")
    docs=Path("docs")
    cat={j["id"]:j for j in json.loads((docs/"bots.json").read_text())}
    champ=(docs/cat[CONTROL]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=PIN: raise ValueError("Wrong incumbent")
    meta=dict(seed=a.seed,boards=a.boards,tapes=TAPES,champion_sha256=PIN,
              graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),base=check_output(["git","rev-parse","HEAD"],text=True).strip())
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        census={}
        for f,shift in (("fit",0),("hold",2000)):
            jobs=[(a.seed+shift+i,i%6,j,b) for i in range(a.boards) for b in (False,True) for j in range(4)]
            census[f]=list(pool.map(census_job,jobs))
            print("census",f,len(census[f]),flush=True)
        gate,chosen=schedule(census)
        r=dict(meta=meta,gate=gate,census_sha256=core.write_raw(a.output.with_suffix(".census.json.gz"),census),
               diagnostics={},diagnostic_pass=False)
        for path,sub in chosen.items():
            z={}
            for f in ("fit","hold"):
                z[f]=list(pool.map(label,sub[f]))
                print(path,f,len(z[f]),flush=True)
                if f=="fit":
                    models={k:model(z[f],k=="context") for k in ("compact","context")}
                    mp=a.output.with_suffix(f".{path}.model.json")
                    save(mp,models)
            r["diagnostics"][path]=dict(hold=metrics(z["hold"],models),
                model_sha256=sha256(mp.read_bytes()).hexdigest(),
                rollout_sha256=core.write_raw(a.output.with_suffix(f".{path}.rollouts.json.gz"),z))
        r["diagnostic_pass"]=ready({k:v["hold"] for k,v in r["diagnostics"].items()})
    save(a.output,r)
    print("done",r["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
