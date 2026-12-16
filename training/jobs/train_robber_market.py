"""Train and gate robber placement accounting for resource scarcity and trade replacement relative to the champion."""
import argparse,json,subprocess
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from train_discard_horizon import init,run,describe
from train_planning_v2 import paired,scores,save
from fit_robber_market import fit
from planning_robber_market import ARCH,configure

def make_candidates(incumbent,nets):
    out=[]
    for n,source,f,width,mode in (
       ("terminal","terminal-0.12",.033,7,"all"),("cautious","terminal-0.38",.049,5,"all"),
       ("tempo","tempo-0.12",.036,8,"all"),("market-impact","tempo-0.38",.037,9,"high-impact"),
       ("same-victim","terminal-0.12",.027,7,"same-victim"),("robust-impact","terminal-0.38",.033,9,"high-impact")):
        c={"weights":nets[source],"floor":f,"width":width,"mode":mode}
        configure(c)
        out.append((n,{**incumbent,"architecture":ARCH,"robber_market":c}))
    return out

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pages",type=Path,required=True)
    parser.add_argument("--incumbent",default="planning-robust-evolution-70")
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--screen-boards",type=int,default=108)
    parser.add_argument("--train-boards",type=int,default=36)
    parser.add_argument("--workers",type=int,default=7)
    parser.add_argument("--rollout-boards",type=int,default=66)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--independent-boards",type=int,default=756)
    parser.add_argument("--mirror-boards",type=int,default=256)
    parser.add_argument("--smoke",action="store_true")
    a=parser.parse_args()
    if not a.smoke and (a.independent_boards<756 or a.mirror_boards<256):parser.error("Insufficient confirmation boards")
    if (not a.smoke and a.seed!=11411000) or max(a.train_boards,a.rollout_boards)>=900 or max(a.independent_boards,a.screen_boards,a.train_boards,a.mirror_boards)>=10000:
        parser.error("Use new disjoint blocks")
    if a.smoke:a.seed+=60000000
    start=perf_counter()
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    exact=(a.pages/roster[a.incumbent]["path"]).read_bytes()
    assert sha256(exact).hexdigest()=="be57a94d82ebab00aa8c2f4fb9cb51b610ec8737d13ad8601e1ebede90aee13d"
    incumbent=json.loads(exact)
    if incumbent.get("architecture")!="planning-winning-offer-v1":parser.error("Use exact Robust Evolution 70 as incumbent")
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    rev=subprocess.check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip()
    meta={"experiment":"paired robber placement accounting for resource scarcity and trade replacement", "ruleset":"classic-knight-preroll-v1",
          "simulator_sha256":sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
          "incumbent":a.incumbent,"incumbent_architecture":incumbent["architecture"],
          "incumbent_config":incumbent,"incumbent_config_sha256":sha256(exact).hexdigest(),"graph_sha256":sha256(graph).hexdigest(),"pages_revision":rev,"pages_tree":subprocess.check_output(["git","-C",str(a.pages),"rev-parse","HEAD:docs"],text=True).strip(),
          "strong_opponents":[a.incumbent,"graph-imitation","planning"],
          "rules":{"opponent_order":"board offset modulo 6", "focal_seats":4,"train_seed":a.seed+1000,"train_boards":a.train_boards,
                   "screen_seed":a.seed+10000,"screen_boards":a.screen_boards,"strong_seed":a.seed+40000,
                   "strong_boards":a.independent_boards,"mirror_seed":a.seed+30000,"mirror_boards":a.mirror_boards,
                   "strict_train_seed":a.seed+4000,"strict_train_boards":a.train_boards,
                   "fitness_weights":{"strong":.7,"conservative":.3},"rollout_boards_per_mode":a.rollout_boards,
                   "rollout_seeds":[a.seed,a.seed+3000],"paired_dice_only_during_counterfactual_fit":True,"screen_minimum_gain":.015,"primary_minimum_gain":.02,
                   "primary_lower_ci_minimum":0,"mirror_lower_ci_minimum":-.03,
                   "conservative_seed":a.seed+20000,"conservative_boards":8 if a.smoke else 108,
                   "conservative_veto":"reject or cancel net-card loss; same mixed rivals, not a promotion gate"},"smoke":a.smoke}
    if a.output.exists():
        report=json.loads(a.output.read_text())
        if any(report.get(k)!=v for k,v in meta.items()): raise SystemExit("Different experiment inputs")
        if report.get("decision"):
            print(report["decision"]); return
    else:
        report=dict(meta); save(a.output,report)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
                            initargs=(str(a.pages/"runtime"),incumbent,graph)) as pool:
        learned=report.get("learned_weights") or fit(pool,a,report)
        configs=make_candidates(incumbent,learned)
        if "initial" not in report:
            samples=run(pool,configs+[("incumbent",incumbent)],a.seed+1000,a.train_boards,
                        checkpoint="train_rows",out=a.output,report=report)
            report["initial"]={name:scores(x) for name,x in samples.items()}
            report["train_boards_raw"]=samples
            print("Initial completed",flush=True);save(a.output,report)
        if "strict_initial" not in report:
            samples=run(pool,configs+[("incumbent",incumbent)],a.seed+4000,a.train_boards,"conservative",
                        checkpoint="strict_train_rows",out=a.output,report=report)
            report["strict_initial"]={name:scores(x) for name,x in samples.items()}
            report["strict_train_boards_raw"]=samples
            print("Strict fitting completed",flush=True);save(a.output,report)
        def fitness(entry):
            n,_=entry
            mixed,strict=report["initial"][n],report["strict_initial"][n]
            return .7*mixed["rate"]+.3*strict["rate"], .7*mixed["mean_vp"]+.3*strict["mean_vp"]
        eligible=[entry for entry in configs if True]
        finalists=sorted(eligible,key=fitness,reverse=True)[:1]
        if "screen" not in report:
            samples=run(pool,finalists+[("incumbent",incumbent)],a.seed+10000,a.screen_boards,
                         checkpoint="screen_rows",out=a.output,report=report)
            n,config=max(finalists,key=lambda x:(scores(samples[x[0]])["rate"],scores(samples[x[0]])["mean_vp"]))
            report.update({"selected":n,"candidate":config,"parameters":config["parameters"],"cards":config["cards"],"trade_premium":config["trade_premium"],"robber_market":config["robber_market"],
                           "screen":{name:scores(x) for name,x in samples.items()},"screen_paired":paired(samples[n],samples["incumbent"])})
            report["screen_boards_raw"]=samples
            print("Screen",n,report["screen_paired"],flush=True);save(a.output,report)
        models=[("candidate",report["candidate"]),("incumbent",incumbent)]
        if "conservative" not in report:
            stress_boards=meta["rules"]["conservative_boards"]
            samples=run(pool,models,a.seed+20000,stress_boards,"conservative","conservative_rows",a.output,report)
            report["conservative"]=describe(samples,a.seed+20000,stress_boards);save(a.output,report)
            print("Conservative",report["conservative"]["paired"],flush=True)
        if not a.smoke and (report["screen_paired"]["gain"]<.015 or any(x["unfinished"] for x in report["screen"].values())):
            report["decision"]="reject: Robber market challenger missed the champion-based screening threshold"
        else:
            if "mirror" not in report:
                samples=run(pool,models,a.seed+30000,a.mirror_boards,"mirror","mirror_rows",a.output,report)
                report["mirror"]=describe(samples,a.seed+30000,a.mirror_boards);save(a.output,report)
            guard=report["mirror"]["paired"]
            if not a.smoke and (guard["ci95"][0]<=-.03 or any(x["unfinished"] for x in report["mirror"]["summary"].values())):
                report["decision"]="reject: incumbent mirror guardrail"
            else:
                samples=run(pool,models,a.seed+40000,a.independent_boards,"strong","strong_rows",a.output,report)
                report["strong"]=describe(samples,a.seed+40000,a.independent_boards)
                gate=report["strong"]["paired"]
                report["decision"]="smoke only" if a.smoke else ("promote" if gate["gain"]>=.02 and gate["ci95"][0]>0 and not any(x["unfinished"] for x in report["strong"]["summary"].values()) else "reject: no verified win-rate improvement on strong validation")
    report["wall_seconds_last_invocation"]=round(perf_counter()-start,2)
    save(a.output,report)
    print(report["decision"],flush=True)

if __name__=="__main__":
    main()
