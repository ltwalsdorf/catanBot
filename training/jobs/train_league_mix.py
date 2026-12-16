"""Train a paired league, retain the exact prior champion-based release gates."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output
from time import perf_counter
import train_discard_horizon as core
from league_mix import IDS,init,play
from league_weights import FITTING_SEED,WIN_WEIGHTS,AXES,LIMIT,initial,resample,compare,delta
from train_discard_horizon import run,describe
from train_planning_v2 import paired,save,scores

core.play=play

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    start=perf_counter()
    catalog={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    ident="planning-robust-evolution-70"
    cfgpath=a.pages/catalog[ident]["path"]
    incumbent=json.loads(cfgpath.read_text())
    assert incumbent["architecture"]=="planning-winning-offer-v1"
    assert sha256(cfgpath.read_bytes()).hexdigest()=="be57a94d82ebab00aa8c2f4fb9cb51b610ec8737d13ad8601e1ebede90aee13d"
    graph=(a.pages/catalog["graph-imitation"]["path"]).read_bytes()
    raw_league={k:(a.pages/catalog[id]["path"]).read_bytes() for k,id in IDS.items()}
    league={k:json.loads(v) for k,v in raw_league.items()}
    rank=json.loads((a.pages/"opponent-ranks.json").read_text())
    calibration={k:{key:rank["models"][id][key] for key in ("wins","games","rank")}
                 for k,id in IDS.items()}
    assert calibration["premium"]==calibration["defense"]=={"wins":114,"games":192,"rank":3}
    regimes=("mixed","premium","defense")
    schedule=((10611000,10613000,10613000),(10616000,10617000,10617000))
    modes=("strong","premium","defense")
    panels={f"fit{g+1}_{r}":(schedule[g][i]+(60000000 if a.smoke else 0),
                       6 if a.smoke else (24,36)[g],modes[i])
            for g in range(2) for i,r in enumerate(regimes)}
    for name,seed,count,mode in (("screen",10621000,108,"strong"),
       ("conservative",10631000,108,"conservative"),("mirror",10641000,256,"mirror"),
       ("strong",10651000,756,"strong"),
       ("premium_diagnostic",10657000,42,"premium"),("defense_diagnostic",10657000,42,"defense"),
       ("offer_diagnostic",10658000,42,"offer")):
        panels[name]=(seed+(60000000 if a.smoke else 0),6 if a.smoke else count,mode)
    reserved=[set(range(s,s+n)) for s,n in set((s,n) for s,n,_ in panels.values())]
    assert len(set.union(*reserved))==sum(map(len,reserved))
    panel_meta={k:{"seed":v[0],"boards":v[1],"mode":v[2]} for k,v in panels.items()}
    meta={"experiment":"paired league selection across near-rated premium and defense trade opponents",
          "incumbent":ident,"incumbent_architecture":incumbent["architecture"],"incumbent_config":incumbent,
          "incumbent_config_sha256":sha256(cfgpath.read_bytes()).hexdigest(),
          "simulator_sha256":sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
          "graph_sha256":sha256(graph).hexdigest(),
          "league_models":IDS,"league_model_sha256":{k:sha256(x).hexdigest() for k,x in raw_league.items()},
          "common_play_calibration":calibration,
          "pages_revision":check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip(),
          "ruleset":"classic-knight-preroll-v1","strong_opponents":[ident,"graph-imitation","planning"],
          "rules":{"panels":panel_meta,"optimizer_seed":FITTING_SEED, "axes":AXES,
                   "max_abs_log_change":LIMIT,"elite_count":4,"generation_populations":[8,8],
                   "focal_seats":4,"opponent_order":"board offset modulo 6",
                   "normal_dice_on_all_panels":True,"fit_regime_minimum_gain":-.09,
                   "fitting_win_weights":WIN_WEIGHTS,"fitting_worst_regime_penalty":.36,"fitting_rms_penalty":.007,
                   "matched_league_swap":"same boards and orders, Premium 31 versus Defense 36; not equal difficulty",
                   "unseen_diagnostic_opponent":"Winning Offer 55",
                   "strict_opponents":"reject or cancel giving away a net card",
                   "screen_minimum_gain":.015,"primary_minimum_gain":.02,"primary_lower_ci_minimum":0,
                   "mirror_lower_ci_minimum":-.03},
          "smoke":a.smoke}
    report=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    if any(report.get(k)!=v for k,v in meta.items()):raise RuntimeError("Mismatched experiment inputs")
    if report.get("decision"):
        print(report["decision"]);return
    save(a.output,report)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
         initargs=(str(a.pages/"runtime"),incumbent,graph,league)) as pool:
        def sample(k,models):
            raw=k+"_boards_raw"
            if raw not in report:
                seed,boards,mode=panels[k]
                panel=run(pool,models,seed,boards,mode,k+"_rows",a.output,report)
                report[raw]=panel
                report[k]={n:scores(rows) for n,rows in panel.items()}
                save(a.output,report)
                print("Finished panel",k,len(models),boards,{n:x["wins"] for n,x in report[k].items()},flush=True)
            return report[raw]
        ref=[("incumbent",incumbent)]
        pop=initial(incumbent)
        report["generations"]=[]
        for g in range(1,3):
            data={r:sample(f"fit{g}_{r}",pop+ref) for r in regimes}
            fitness=compare(pop,data,incumbent)
            order=sorted(pop,key=lambda pair:(fitness[pair[0]]["eligible"],fitness[pair[0]]["fitness"],pair[0]),
                         reverse=True)
            report["generations"].append({"generation":g,"configs":dict(pop),"rank":fitness,
                                          "ordered":[n for n,_ in order]})
            save(a.output,report)
            if g<2:
                pop,distribution=resample(incumbent,order)
                report["generations"][-1]["next_distribution"]=distribution
                save(a.output,report)
        n,candidate=order[0]
        report.update(selected=n,candidate=candidate,parameters=candidate["parameters"],
                      league_weight_delta=delta(candidate,incumbent))
        save(a.output,report)
        if not fitness[n]["eligible"] and not a.smoke:
            report["decision"]="reject: no finalist satisfied all three fitting floors"
        else:
            screen=sample("screen",[(n,candidate),*ref])
            report["screen_paired"]=paired(screen[n],screen["incumbent"])
            print("Screen",n,report["screen_paired"],flush=True)
            save(a.output,report)
            finalists=[("candidate",candidate),*ref]
            def confirm(k):
                rows=sample(k,finalists)
                seed,boards,_=panels[k]
                report[k]=describe(rows,seed,boards)
                save(a.output,report)
                return report[k]
            confirm("conservative")
            for extra in ("premium_diagnostic","defense_diagnostic","offer_diagnostic"):
                confirm(extra)
            screen_pass=report["screen_paired"]["gain"]>=.015 and not any(x["unfinished"] for x in report["screen"].values())
            if not a.smoke and not screen_pass:
                report["decision"]="reject: league-tuned weights missed the champion-based screening threshold"
            else:
                mirror=confirm("mirror")
                if not a.smoke and (mirror["paired"]["ci95"][0]<=-.03 or any(x["unfinished"] for x in mirror["summary"].values())):
                    report["decision"]="reject: incumbent mirror guardrail"
                else:
                    strong=confirm("strong")
                    gate=strong["paired"]
                    good=gate["gain"]>=.02 and gate["ci95"][0]>0 and not any(x["unfinished"] for x in strong["summary"].values())
                    report["decision"]="smoke only" if a.smoke else ("promote" if good else "reject: no verified win-rate improvement on strong validation")
    report["wall_seconds_last_invocation"]=round(perf_counter()-start,2)
    save(a.output,report)
    print(report["decision"],flush=True)

if __name__=="__main__":
    main()
