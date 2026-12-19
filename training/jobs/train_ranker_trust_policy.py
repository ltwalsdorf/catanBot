"""Choose when to trust a frozen legal-move ranker by paired whole-game return."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from simulator import Action
from train_coverage_first_rank import source,write_raw
from train_expert_disagreement import locked
from train_menu_contrast_rank import capture,score
from train_planning_v2 import save,paired
import train_policy_vote_rank as prior

SEED=40647000
MODEL=Path("experiments/challengers/386/paired.model.json")
PIN="f78193a47258d538f6ad690a39298783bef7e107f346c8e48245f505e8633144"
TRUST={"early":(3,5,.005),"late":(6,7,.005),"all":(3,7,.005),"confident":(3,7,.02)}
MODEL_RAW=None


def init(root,champ,graph,model):
    global MODEL_RAW
    prior.base.init(root,champ,graph)
    MODEL_RAW=model


def alternative(p,mode,standing,model,control=False):
    lo,hi,floor=TRUST[mode]
    if not lo<=standing<=hi:
        return 0
    values=[score(p,i,model) for i in range(1,len(p["actions"]))]
    candidate=max(range(1,len(p["actions"])),key=lambda i:(values[i-1],-i))
    if values[candidate-1]<floor:
        return 0
    return 1 if control else candidate


def play(job):
    seed,order,seat,strict,mode,arm=job
    s=source(seed,order,seat,strict)
    edits=Counter()
    last_turn=None
    eligible=0
    for i in range(20000):
        g=s.game
        if g.winner is not None:
            return dict(seed=seed,order=order,seat=seat,strict=strict,mode=mode,arm=arm,
                        winner=g.winner,win=int(g.winner==seat),turn=g.turn,vp=g.score(seat,True),
                        eligible=eligible,edits=dict(edits))
        b,v=s.decision()
        was=locked(b)
        a=b.choose(v)
        if arm!="anchor" and v.seat==seat and v.turn!=last_turn and not was and not locked(b):
            p=capture(b,v,a,i)
            if p:
                j=alternative(p,mode,v.scores[seat],MODEL_RAW,arm=="control")
                eligible+=1
                if j:
                    k,x=p["actions"][j]["move"]
                    edits[a.kind+">"+k]+=1
                    a=Action(k,tuple(x))
                    last_turn=v.turn
        s.advance(a)
    raise ValueError("Unfinished game")


def batches(rows,arm,mode,strict):
    group=[r for r in rows if r["strict"]==strict and r["arm"]==arm
           and (arm=="anchor" or r["mode"]==mode)]
    boards={}
    for r in group:
        boards.setdefault(r["seed"],[]).append(r)
    if any(sorted(q["seat"] for q in g)!=list(range(4)) for g in boards.values()):
        raise ValueError("Incomplete seats")
    raw=[[i,sum(r["win"] for r in rr),4,0,sum(r["vp"] for r in rr)] for i,rr in sorted(boards.items())]
    return dict(n=len(group),wins=sum(r["win"] for r in group),
                activations=sum(sum(r["edits"].values()) for r in group),
                edited_games=sum(bool(r["edits"]) for r in group)),raw


def view(rows,mode,arms):
    out={}
    for strict in (False,True):
        q={a:batches(rows,a,mode,strict) for a in arms}
        out[str(int(strict))]=dict(stats={a:t[0] for a,t in q.items()},
                                  pairs={a:paired(t[1],q["anchor"][1]) for a,t in q.items() if a!="anchor"})
        if "control" in q:
            out[str(int(strict))]["ranker_vs_control"]=paired(q["ranker"][1],q["control"][1])
    return out


def select(fit):
    scored={}
    for m,s in fit.items():
        normal=s["0"]["pairs"]["ranker"]["gain"]
        strict=s["1"]["pairs"]["ranker"]["gain"]
        exposure=min(s[b]["stats"]["ranker"]["edited_games"] for b in ("0","1"))
        scored[m]=dict(value=min(normal,strict)+.25*(normal+strict),
                       eligible=(exposure>=8 and min(normal,strict)>=-.025))
    allowed=[k for k in scored if scored[k]["eligible"]]
    winner=max(allowed,key=lambda k:(scored[k]["value"],k)) if allowed else None
    return winner,scored


def ready(h):
    return (h["0"]["pairs"]["ranker"]["gain"]>=.015 and h["1"]["pairs"]["ranker"]["gain"]>=0
            and all(q["ranker_vs_control"]["gain"]>0 and q["stats"]["ranker"]["edited_games"]>=8 for q in h.values()))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if a.seed<40647000:
        p.error("Require fresh band beyond ranker fit and prior holdouts")
    docs=Path("docs")
    cat={k["id"]:k for k in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (prior.CONTROL,"graph-imitation")]
    data=MODEL.read_bytes()
    if sha256(champ).hexdigest()!=prior.PIN or sha256(data).hexdigest()!=PIN:
        raise ValueError("Wrong pinned model")
    raw=json.loads(data)["heads"]["raw"]
    report=dict(seed=a.seed,params=TRUST,pins=dict(champion=prior.PIN,graph=sha256(graph).hexdigest(),
                model=PIN,job=sha256(Path(__file__).read_bytes()).hexdigest(),
                simulator=sha256(Path("simulator.py").read_bytes()).hexdigest()),
                fit_boards=24,hold_boards=[36,24],hold_offset=2000,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),passed=False,hashes={})
    def jobs(phase,mode=None):
        for strict in (False,True):
            n=report["fit_boards"] if phase=="fit" else report["hold_boards"][int(strict)]
            for i in range(n):
                seed=a.seed+i+(0 if phase=="fit" else report["hold_offset"])
                for seat in range(4):
                    yield (seed,i%6,seat,strict,"none","anchor")
                    if phase=="fit":
                        for m in TRUST:
                            yield (seed,i%6,seat,strict,m,"ranker")
                    else:
                        for arm in ("ranker","control"):
                            yield (seed,i%6,seat,strict,mode,arm)
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champ),graph,raw)) as pool:
        fitting=list(pool.map(play,jobs("fit"),chunksize=2))
        report["hashes"]["fit"]=write_raw(a.output.with_suffix(".fit.json.gz"),fitting)
        report["fit"]={m:view(fitting,m,("anchor","ranker")) for m in TRUST}
        m,objective=select(report["fit"])
        report.update(selected=m,objective=objective)
        artifact=a.output.with_suffix(".model.json")
        save(artifact,dict(source_sha256=PIN,selected=m,objective=objective))
        report["selection_sha256"]=sha256(artifact.read_bytes()).hexdigest()
        print("frozen",m,objective,flush=True)
        if m is not None:
            held=list(pool.map(play,jobs("hold",m),chunksize=2))
            report["hashes"]["hold"]=write_raw(a.output.with_suffix(".hold.json.gz"),held)
            report["hold"]=view(held,m,("anchor","ranker","control"))
            report["passed"]=ready(report["hold"])
    save(a.output,report)
    print("done",report["passed"],flush=True)


if __name__=="__main__":
    main()
