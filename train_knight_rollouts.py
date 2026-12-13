"""Fit Knight play-or-hold rollout through whole-game wins in a stronger population."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import argparse
import json
import subprocess
from time import perf_counter

from planning_knight_rollouts import policy
from fit_knight_rollouts import fit
from run import simulate
from train_planning_v2 import paired,scores,save
import validate_strong as standard
import sys
sys.modules.setdefault('train_knight_rollouts',sys.modules[__name__])

_INCUMBENT=None


def init(root, incumbent, graph):
    global _INCUMBENT
    _INCUMBENT=incumbent
    standard.initialize(incumbent["parameters"],incumbent["parameters"],root,graph)


def current_incumbent():
    return _INCUMBENT


def seats_for(config,seed,focal,lineup):
    others=iter(lineup)
    seats=[]
    for seat in range(4):
        if seat==focal:
            seats.append(policy(seed*4+seat,seat,config))
        else:
            k=next(others)
            seats.append(policy(seed*4+seat,seat,_INCUMBENT) if k=="incumbent" else standard.bot(k,seed,seat))
    return seats


def play(job):
    name, config, seed, order, mode = job
    wins=inf=vp=0
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[order]
    for focal in range(4):
        seats=seats_for(config,seed,focal,lineup)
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


def make_candidates(incumbent,weights):
    return [(f"knight-fit-{m}-{scale}",{"architecture":"planning-knight-rollouts-v1",
          "parameters":incumbent["parameters"],"snake":incumbent["snake"],"cards":incumbent["cards"],
          "counteroffer":incumbent["counteroffer"],"monopoly":incumbent["monopoly"],
          "knight_fit":{"weights":w,"cut":scale}})
            for m,w in enumerate(weights) for scale in (-.14,-.08,-.04,-.015,0,.025)]


def describe(data,seed,boards):
    return {"panel_start":seed,"boards":boards,"summary":{k:scores(x) for k,x in data.items()},
            "paired":paired(data["candidate"],data["incumbent"]),"results":data}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pages",type=Path,required=True)
    parser.add_argument("--incumbent",default="planning-monopoly-22")
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--screen-boards",type=int,default=72)
    parser.add_argument("--train-boards",type=int,default=18)
    parser.add_argument("--workers",type=int,default=7)
    parser.add_argument("--fit-boards",type=int,default=120)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--independent-boards",type=int,default=756)
    parser.add_argument("--mirror-boards",type=int,default=256)
    parser.add_argument("--smoke",action="store_true")
    a=parser.parse_args()
    if not a.smoke and (a.independent_boards<756 or a.mirror_boards<256):parser.error("Insufficient confirmation boards")
    if a.seed<4871000 or max(a.independent_boards,a.screen_boards,a.mirror_boards)>=10000 or not 0<a.fit_boards<3000 or not 0<a.train_boards<7000:
        parser.error("Use new disjoint blocks")
    start=perf_counter()
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    incumbent=json.loads((a.pages/roster[a.incumbent]["path"]).read_text())
    if incumbent.get("architecture")!="planning-monopoly-v1":parser.error("Use the full released Monopoly champion")
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    rev=subprocess.check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip()
    meta={"experiment":"paired Knight play-or-hold rollout training",
          "incumbent":a.incumbent,"incumbent_architecture":incumbent["architecture"],
          "incumbent_config":incumbent,"graph_sha256":sha256(graph).hexdigest(),"pages_revision":rev,
          "strong_opponents":[a.incumbent,"graph-imitation","planning"],
          "rules":{"opponent_order":"board offset modulo 6", "focal_seats":4,"fit_seed":a.seed,"fit_boards":a.fit_boards,"train_seed":a.seed+3000,"train_boards":a.train_boards,
                   "screen_seed":a.seed+10000,"screen_boards":a.screen_boards,"strong_seed":a.seed+20000,
                   "strong_boards":a.independent_boards,"mirror_seed":a.seed+30000,"mirror_boards":a.mirror_boards,
                   "trials":12,"screen_minimum_gain":.015,"primary_minimum_gain":.02,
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
        w=report.get("learned_weights") or fit(pool,a.seed,a.fit_boards,report,a.output)
        configs=make_candidates(incumbent,w)
        if "initial" not in report:
            samples=run(pool,configs+[("incumbent",incumbent)],a.seed+3000,a.train_boards,
                        checkpoint="train_rows",out=a.output,report=report)
            report["initial"]={name:scores(x) for name,x in samples.items()}
            report["train_boards_raw"]=samples
            print("Initial completed",flush=True);save(a.output,report)
        finalists=sorted(configs,key=lambda x:(report["initial"][x[0]]["rate"],report["initial"][x[0]]["mean_vp"]),reverse=True)[:4]
        if "screen" not in report:
            samples=run(pool,finalists+[("incumbent",incumbent)],a.seed+10000,a.screen_boards,
                         checkpoint="screen_rows",out=a.output,report=report)
            n,config=max(finalists,key=lambda x:(scores(samples[x[0]])["rate"],scores(samples[x[0]])["mean_vp"]))
            report.update({"selected":n,"candidate":config,"parameters":config["parameters"],"cards":config["cards"],"knight_fit":config["knight_fit"],
                           "screen":{name:scores(x) for name,x in samples.items()},"screen_paired":paired(samples[n],samples["incumbent"])})
            report["screen_boards_raw"]=samples
            print("Screen",n,report["screen_paired"],flush=True);save(a.output,report)
        models=[("candidate",report["candidate"]),("incumbent",incumbent)]
        if not a.smoke and report["screen_paired"]["gain"]<.015:
            report["decision"]="reject: Knight play-or-hold rollout did not transfer on the strong selection panel"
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
