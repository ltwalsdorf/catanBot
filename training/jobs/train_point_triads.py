"""Census and fit three-action late-middle-game city and settlement choices."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

from simulator import Action
from train_expert_disagreement import locked
from train_planning_v2 import save
import train_choice_tape_rank as choice

core=choice.core
fw=choice.fw
KINDS=("city","settlement")
ROLES=("natural","alternative")
SEED=46447000
BOARDS=72
QUOTA={"fit":6,"hold":5}
TAPES={"fit":6,"hold":8}


def capture(bot,v,a,step):
    if not 4<=v.scores[v.seat]<=7:
        return {}
    moves=core.capture(bot,v,a,{},step)
    if not moves:
        return {}
    wait=moves.get(a.kind+">end")
    options={}
    for point in KINDS:
        point_move=moves.get(a.kind+">"+point)
        other=[p for d,p in moves.items() if d.split(">")[1] not in (*KINDS,"end")]
        if a.kind==point or a.kind=="end":
            if not other or (a.kind==point and not wait) or (a.kind=="end" and not point_move):
                continue
            best=max(other,key=lambda p:(p["x"][-1],p["actions"][1]))
            p,q=(best,wait) if a.kind==point else (point_move,best)
        elif a.kind not in KINDS and point_move and wait:
            p,q=point_move,wait
        else:
            continue
        role="natural" if a.kind==point else "alternative"
        options[point+"/"+role]=dict(step=step,turn=v.turn,standing=v.scores[v.seat],
                    actions=[*p["actions"],q["actions"][1]],x=[p["x"],q["x"]])
    return options


def census(keys):
    sim=core.source(*keys)
    menus={}
    for step in range(20000):
        if sim.game.winner is not None or len(menus)==4:
            return {**dict(zip(fw.KEYS,keys,strict=True)),"menus":menus}
        bot,v=sim.decision()
        before=locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and not before and not locked(bot):
            for k,p in capture(bot,v,a,step).items():
                menus.setdefault(k,p)
        sim.advance(a)
    raise RuntimeError("Unfinished natural trajectory")


def coverage(rows):
    return {point:{f"{int(s)}/{role}":len({r["seed"] for r in rows if r["strict"]==s
                                         and point+"/"+role in r["menus"]})
                   for s in (False,True) for role in ROLES} for point in KINDS}


def select(rows,fold,points):
    selected=[]
    for strict in (False,True):
        used=set()
        groups={point+"/"+role:[r for r in rows if r["strict"]==strict and point+"/"+role in r["menus"]]
                for point in points for role in ROLES}
        for k in sorted(groups,key=lambda k:(len({r["seed"] for r in groups[k]}),k)):
            counts=Counter()
            for _ in range(QUOTA[fold]):
                available=[r for r in groups[k] if r["seed"] not in used]
                if not available:
                    return []
                r=min(available,key=lambda r:(counts["seat",r["seat"]]+counts["order",r["order"]],
                      sha256(f'{k}/{r["seed"]}/{r["seat"]}'.encode()).digest()))
                used.add(r["seed"])
                counts.update((("seat",r["seat"]),("order",r["order"])))
                selected.append({**{name:r[name] for name in fw.KEYS},"bucket":k,"position":r["menus"][k]})
    return selected


def label(work):
    r,n=work
    p=r["position"]
    sim=core.source(*(r[k] for k in fw.KEYS))
    for i in range(p["step"]+1):
        bot,v=sim.decision()
        before=locked(bot)
        a=bot.choose(v)
        if i!=p["step"]:
            sim.advance(a)
    moves=[Action(k,tuple(args)) for k,args in p["actions"]]
    if v.seat!=r["seat"] or before or locked(bot) or capture(bot,v,a,i).get(r["bucket"])!=p or not all(m in v.actions for m in moves):
        raise ValueError("Protected or unreproducible point menu")
    tapes=choice.pairs.keys(r,n)
    return dict(r,position=dict(p,tapes=tapes,outcomes=[
        [choice.pairs.prior.branch(sim,m,t,r["seat"]) for m in moves] for t in tapes]))


def jobs(fold):
    off={"fit":0,"hold":2000}[fold]
    return [(SEED+off+i,i%6,s,b) for i in range(BOARDS) for s in range(4) for b in (False,True)]


def supported(cov,fold):
    return [p for p in KINDS if min(cov[p].values())>=QUOTA[fold]]


def setup():
    init,pins=fw.setup()
    for k,p in (("point_job",Path(__file__)),("choice_job",Path(choice.__file__)),("legal_features",Path(core.__file__))):
        pins[k]=sha256(p.read_bytes()).hexdigest()
    return init,pins


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    out=a.output
    out.parent.mkdir(parents=True,exist_ok=True)
    init,pins=setup()
    report=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=SEED,
             boards=BOARDS,quota=QUOTA,tapes=TAPES,pins=pins,files={},coverage={},gate=False)
    def raw(name,rows):
        report["files"][name]=core.write_raw(out.with_suffix(f".{name}.json.gz"),rows)
    pools={}
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            rows=list(pool.map(census,jobs(fold),chunksize=3))
            pools[fold]=rows
            raw(fold+"-census",rows)
            report["coverage"][fold]=coverage(rows)
            print(fold,report["coverage"][fold],flush=True)
            if fold=="fit":
                report["fit_supported"]=supported(report["coverage"][fold],fold)
                if not report["fit_supported"]:
                    break
        points=report["fit_supported"]
        if points and set(points)<=set(supported(report["coverage"]["hold"],"hold")):
            selected={f:select(pools[f],f,points) for f in pools}
            if all(selected.values()):
                for fold in ("fit","hold"):
                    data=list(pool.map(label,((r,TAPES[fold]) for r in selected[fold])))
                    raw(fold+"-labels",data)
                    if fold=="fit":
                        model=choice.fit(data)
                        m=out.with_suffix(".model.json")
                        save(m,model)
                        report["files"]["model"]=sha256(m.read_bytes()).hexdigest()
                    report[fold]=choice.metrics(data,model)
                    report[fold+"_families"]={p:choice.metrics([r for r in data if r["bucket"].startswith(p+"/")],model)
                                              for p in points}
                    print(fold,report[fold],flush=True)
                report["gate"]=choice.gate(report["hold"])
    report["decision"]=("Queue independent full-game validation" if report["gate"] else
                        "No advancement from conditional diagnostic" if "hold" in report else
                        "Insufficient board-distinct point menus; no outcome labels")
    save(out,report)


if __name__=="__main__":
    main()
