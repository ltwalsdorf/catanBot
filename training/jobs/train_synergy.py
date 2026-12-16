"""Fit combined development-card and trade features through whole-game wins in a stronger population."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from random import Random
import argparse
import json
import subprocess
from time import perf_counter

from planning_synergy import policy
from run import simulate
from train_planning_v2 import paired,scores,save
import validate_strong as standard

_INCUMBENT=None


def init(root, incumbent, graph):
    global _INCUMBENT
    _INCUMBENT=incumbent
    standard.initialize(incumbent["parameters"],incumbent["parameters"],root,graph)


def play(job):
    name, config, seed, order, mode = job
    wins=inf=vp=0
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[order]
    for focal in range(4):
        others=iter(lineup)
        seats=[]
        for seat in range(4):
            if seat==focal:
                seats.append(policy(seed*4+seat,seat,config))
            else:
                k=next(others)
                seats.append(policy(seed*4+seat,seat,_INCUMBENT) if k=="incumbent" else standard.bot(k,seed,seat))
        g,_=simulate(seed,bots=seats,resource_observers=True)
        wins+=g.winner==focal
        inf+=g.winner is None
        vp+=g.score(focal,True)
    return name,[seed,wins,4,inf,vp]


def run(pool, configs, seed, boards, mode="strong", checkpoint=None, out=None, report=None):
    rows=report.pop(checkpoint,{name:[] for name,_ in configs}) if checkpoint else {name:[] for name,_ in configs}
    have={name:{r[0] for r in entries} for name,entries in rows.items()}
    jobs=((n,c,seed+i,i%6,mode) for i in range(boards) for n,c in configs if seed+i not in have[n])
    for j,(name,row) in enumerate(pool.map(play,jobs,chunksize=2),1):
        rows[name].append(row)
        if checkpoint and j%96==0:
            save(out,{**report,checkpoint:rows})
            print(mode,sum(map(len,rows.values())),"board rows of",boards*len(configs),flush=True)
    for x in rows.values():
        x.sort()
        if [r[0] for r in x]!=list(range(seed,seed+boards)): raise ValueError("Missing board rows")
    return rows


def make_candidates(incumbent,seed,trials):
    rng=Random(seed)
    roots=Path(__file__).resolve().parents[2]/"experiments"
    card=json.loads((roots/"challengers/005/challenger-05-cards.json").read_text())["candidate"]
    trade=json.loads((roots/"challengers/004/challenger-04-trade.json").read_text())["candidate"]
    if card["parameters"]!=incumbent["parameters"] or trade["parameters"]!=incumbent["parameters"]:
        raise ValueError("Ablations require an identical parent policy")
    def config(c,t):
        return {"architecture":"planning-synergy-v1","parameters":incumbent["parameters"],
                "cards":{k:round(v*c,6) for k,v in card["cards"].items()},
                "trade":{k:round(v*t,6) for k,v in trade["trade"].items()}}
    starters=[("combined-original",1,1),("card-led",1.25,.55),("trade-led",.55,1.25),
              ("low-strength",.55,.55),("high-strength",1.45,1.45),
              ("late-cards",1.75,.8),("guarded-trading",.8,1.75)]
    for j in range(trials):
        c,t=[max(.2,min(2.8,rng.lognormvariate(-.06,.44))) for _ in range(2)]
        starters.append((f"blend-{j+1:02d}",c,t))
    return [(n,config(c,t)) for n,c,t in starters], [
            ("cards-only",config(1,0)),("trade-only",config(0,1))]


def ablation_interaction(rows):
    # Compare the four predefined corners of the factorial design on the same boards.
    joint, card, trade, anchor=[rows[k] for k in
                              ("combined-original","cards-only","trade-only","incumbent")]
    interactions=[j[1]/j[2]-c[1]/c[2]-t[1]/t[2]+a[1]/a[2] for j,c,t,a in zip(joint,card,trade,anchor)]
    from train_planning_v2 import ci
    return {"gain":sum(interactions)/len(interactions),"ci95":ci(interactions)}


def describe(data,seed,boards):
    return {"panel_start":seed,"boards":boards,"summary":{k:scores(x) for k,x in data.items()},
            "paired":paired(data["candidate"],data["incumbent"]),"results":data}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pages",type=Path,required=True)
    parser.add_argument("--incumbent",default="planning-outcome-01")
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--screen-boards",type=int,default=72)
    parser.add_argument("--train-boards",type=int,default=18)
    parser.add_argument("--workers",type=int,default=7)
    parser.add_argument("--trials",type=int,default=12)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--independent-boards",type=int,default=756)
    parser.add_argument("--mirror-boards",type=int,default=256)
    parser.add_argument("--smoke",action="store_true")
    a=parser.parse_args()
    if not a.smoke and (a.independent_boards<756 or a.mirror_boards<256):parser.error("Insufficient confirmation boards")
    if a.seed<2571000 or max(a.independent_boards,a.screen_boards,a.train_boards,a.mirror_boards)>=10000:
        parser.error("Use new disjoint blocks")
    start=perf_counter()
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    incumbent=json.loads((a.pages/roster[a.incumbent]["path"]).read_text())
    if incumbent.get("architecture")!="planning-v2":parser.error("Use the documented planning-v2 parent")
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    configs,ablations=make_candidates(incumbent,a.seed,a.trials)
    rev=subprocess.check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip()
    meta={"experiment":"paired combined development-card and trade optimization",
          "incumbent":a.incumbent,"graph_sha256":sha256(graph).hexdigest(),"pages_revision":rev,
          "strong_opponents":[a.incumbent,"graph-imitation","planning"],
          "rules":{"opponent_order":"board offset modulo 6", "focal_seats":4,"train_seed":a.seed,"train_boards":a.train_boards,
                   "screen_seed":a.seed+10000,"screen_boards":a.screen_boards,"strong_seed":a.seed+20000,
                   "strong_boards":a.independent_boards,"mirror_seed":a.seed+30000,"mirror_boards":a.mirror_boards,
                   "trials":a.trials,"screen_minimum_gain":.015,"primary_minimum_gain":.02,
                   "primary_lower_ci_minimum":0,"mirror_lower_ci_minimum":-.03},"smoke":a.smoke}
    if a.output.exists():
        report=json.loads(a.output.read_text())
        if any(report.get(k)!=v for k,v in meta.items()): raise SystemExit("Different experiment inputs")
        if report.get("decision"):
            print(report["decision"]); return
    else:
        report=dict(meta); save(a.output,report)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
                            initargs=(str(a.pages/"runtime"),incumbent,graph)) as pool:
        if "initial" not in report:
            samples=run(pool,configs+ablations+[("incumbent",incumbent)],a.seed,a.train_boards,
                        checkpoint="train_rows",out=a.output,report=report)
            report["initial"]={name:scores(x) for name,x in samples.items()}
            report["train_boards_raw"]=samples
            print("Initial completed",flush=True);save(a.output,report)
        finalists=sorted(configs,key=lambda x:(report["initial"][x[0]]["rate"],report["initial"][x[0]]["mean_vp"]),reverse=True)[:4]
        if "screen" not in report:
            extra=[] if any(n=="combined-original" for n,_ in finalists) else [configs[0]]
            samples=run(pool,finalists+extra+ablations+[("incumbent",incumbent)],a.seed+10000,a.screen_boards,
                         checkpoint="screen_rows",out=a.output,report=report)
            n,config=max(finalists,key=lambda x:(scores(samples[x[0]])["rate"],scores(samples[x[0]])["mean_vp"]))
            report.update({"selected":n,"candidate":config,"parameters":config["parameters"],"cards":config["cards"],"trade":config["trade"],
                           "screen_interaction":ablation_interaction(samples),
                           "screen":{name:scores(x) for name,x in samples.items()},"screen_paired":paired(samples[n],samples["incumbent"])})
            report["screen_boards_raw"]=samples
            print("Screen",n,report["screen_paired"],flush=True);save(a.output,report)
        models=[("candidate",report["candidate"]),("incumbent",incumbent)]
        if not a.smoke and report["screen_paired"]["gain"]<.015:
            report["decision"]="reject: combined policy search did not transfer on the strong selection panel"
        else:
            if "mirror" not in report:
                samples=run(pool,models,a.seed+30000,a.mirror_boards,"mirror","mirror_rows",a.output,report)
                report["mirror"]=describe(samples,a.seed+30000,a.mirror_boards);save(a.output,report)
            guard=report["mirror"]["paired"]
            if not a.smoke and (guard["ci95"][0]<=-.03 or any(x["unfinished"] for x in report["mirror"]["summary"].values())):
                report["decision"]="reject: incumbent mirror guardrail"
            else:
                samples=run(pool,models,a.seed+20000,a.independent_boards,"strong","strong_rows",a.output,report)
                report["strong"]=describe(samples,a.seed+20000,a.independent_boards)
                gate=report["strong"]["paired"]
                report["decision"]="smoke only" if a.smoke else ("promote" if gate["gain"]>=.02 and gate["ci95"][0]>0 and not any(x["unfinished"] for x in report["strong"]["summary"].values()) else "reject: no verified win-rate improvement on strong validation")
    report["wall_seconds_last_invocation"]=round(perf_counter()-start,2)
    save(a.output,report)
    print(report["decision"],flush=True)

if __name__=="__main__":
    main()
