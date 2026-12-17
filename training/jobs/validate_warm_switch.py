"""Prospective screening of the fixed early strategy switch from Challenger 301."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from collect_search_teacher import init
from fit_dense_value import CONTROL,PIN
from run import Simulation
import train_discard_horizon as core
from train_planning_v2 import paired,save
from train_warm_policy import compatible,switch
import validate_strong as standard

ARMS=("incumbent","warm_switch","fixed_winning_offer")
ALT="planning-winning-offer-55"
START=12


def can_switch(bot,view,focal,switched):
    return (not switched and view.turn>=START and view.seat==focal and
            view.phase=="roll" and view.offer is None and not getattr(bot,"cert_queue",()))


def play(job):
    seed,order,seat,strict,arm,cfg=job
    focal=cfg[1] if arm=="fixed_winning_offer" else cfg[0]
    rivals=standard.ORDERS[order]
    sim=Simulation(seed,core.seats_for(focal,seed,seat,rivals,strict),resource_observers=True)
    other=core.policy(0,seat,cfg[1]) if arm=="warm_switch" else None
    switched=None
    g=sim.game
    for _ in range(20000):
        if g.winner is not None:
            break
        bot,v=sim.decision()
        if other is not None and can_switch(bot,v,seat,switched is not None):
            switch(bot,other)
            switched=v.turn
        sim.advance(bot.choose(v))
    return dict(seed=seed,order=order,seat=seat,strict=strict,arm=arm,
                win=int(g.winner==seat),winner=g.winner,turn=g.turn,switch_turn=switched,vp=g.score(seat,True))


def name(strict):
    return "strict" if strict else "ordinary"


def results(rows):
    outcomes={}
    for strict in (False,True):
        arm_rows={}
        stats={}
        for arm in ARMS:
            data=[r for r in rows if r["strict"]==strict and r["arm"]==arm]
            b=defaultdict(list)
            for r in data:b[r["seed"]].append(r)
            if not b or any(sorted(r["seat"] for r in d)!=list(range(4)) for d in b.values()):
                raise ValueError("Missing matched seat")
            arm_rows[arm]=[[seed,sum(r["win"] for r in d),4,sum(r["winner"] is None for r in d),
                            sum(r["vp"] for r in d)] for seed,d in sorted(b.items())]
            stats[arm]=dict(games=len(data),wins=sum(r["win"] for r in data),
                            incomplete=sum(r["winner"] is None for r in data),
                            switch_turns=dict(Counter(r["switch_turn"] for r in data if r["switch_turn"] is not None)))
        outcomes[name(strict)]=dict(arms=stats,
            vs_incumbent=paired(arm_rows["warm_switch"],arm_rows["incumbent"]),
            vs_fixed_winning_offer=paired(arm_rows["warm_switch"],arm_rows["fixed_winning_offer"]))
    screen=outcomes["ordinary"]
    passed=screen["vs_incumbent"]["gain"]>=.015 and not any(x["incomplete"] for x in screen["arms"].values())
    return dict(passed_initial_screen=passed,outcomes=outcomes)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--seed",type=int,default=32147000)
    p.add_argument("--ordinary",type=int,default=108)
    p.add_argument("--strict",type=int,default=48)
    a=p.parse_args()
    if any(x<=0 or x>=1000 or x%6 for x in (a.ordinary,a.strict)):
        p.error("Require full six-board blocks")
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    cf=[(docs/cat[k]["path"]).read_bytes() for k in (CONTROL,ALT)]
    hashes=[sha256(b).hexdigest() for b in cf]
    if hashes[0]!=PIN:raise ValueError("Wrong champion")
    cfg=[json.loads(b) for b in cf]
    if not compatible(*cfg):raise ValueError("Incompatible strategy configs")
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    candidate=dict(anchor=CONTROL,anchor_sha256=hashes[0],target=ALT,target_sha256=hashes[1],
                   first_eligible_turn=START,phase="roll",require_empty_offer=True,protect_certificate=True,
                   runtime_change=["policy","weights"])
    model=a.output.with_suffix(".model.json")
    save(model,candidate)
    meta=dict(model_sha256=sha256(model.read_bytes()).hexdigest(),seed=a.seed,
              head=check_output(["git","rev-parse","HEAD"],text=True).strip(),
              ordinary=a.ordinary,strict=a.strict,
              graph_sha256=sha256(graph).hexdigest(),source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
              simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest())
    checkpoint=a.output.with_suffix(".partial.json")
    rows={}
    if checkpoint.exists():
        old=json.loads(checkpoint.read_text())
        if old["meta"]!=meta:raise ValueError("Incompatible checkpoint")
        rows={(r["seed"],r["seat"],r["arm"]):r for r in old["rows"]}
    jobs=[(a.seed+1000*strict+i,i%6,seat,strict,arm,cfg)
          for strict,n in ((False,a.ordinary),(True,a.strict)) for i in range(n)
          for seat in range(4) for arm in ARMS if (a.seed+1000*strict+i,seat,arm) not in rows]
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),cfg[0],graph)) as pool:
        for i,r in enumerate(pool.map(play,jobs,chunksize=2),1):
            rows[r["seed"],r["seat"],r["arm"]]=r
            if i%96==0 or i==len(jobs):
                save(checkpoint,dict(meta=meta,rows=list(rows.values())))
                print(i,"of",len(jobs),"fresh full games",flush=True)
    ordered=[rows[k] for k in sorted(rows)]
    z=a.output.with_suffix(".episodes.json.gz")
    with z.open("wb") as raw,gzip.GzipFile(fileobj=raw,mode="wb",filename="",mtime=0) as g:
        g.write(json.dumps(ordered,separators=(",",":")).encode())
    report=results(ordered)
    save(a.output,dict(meta=meta,raw_sha256=sha256(z.read_bytes()).hexdigest(),games=len(ordered),**report))
    checkpoint.unlink(missing_ok=True)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
