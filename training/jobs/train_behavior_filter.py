"""Measure first action divergence, then train and gate only behaviorally distinct weight profiles."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output
from time import perf_counter
from fit_behavior_filter import population,prefit,AXES,SHAPES
from train_discard_horizon import init,run,describe
from train_planning_v2 import paired,scores,save

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    start=perf_counter()
    a.coverage_seed=11011000+(60000000 if a.smoke else 0)
    catalog={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    ident="planning-robust-evolution-70"
    cfgpath=a.pages/catalog[ident]["path"]
    incumbent=json.loads(cfgpath.read_text())
    assert incumbent["architecture"]=="planning-winning-offer-v1"
    assert sha256(cfgpath.read_bytes()).hexdigest()=="be57a94d82ebab00aa8c2f4fb9cb51b610ec8737d13ad8601e1ebede90aee13d"
    graph=(a.pages/catalog["graph-imitation"]["path"]).read_bytes()
    panels={}
    for name,seed,count,mode in (
        ("fit_mixed",11015000,48,"strong"),("fit_strict",11016000,48,"conservative"),("fit_mirror",11017000,48,"mirror"),
        ("screen",11021000,108,"strong"),("conservative",11031000,108,"conservative"),
        ("mirror",11041000,256,"mirror"),("strong",11051000,756,"strong")):
        panels[name]=(seed+(60000000 if a.smoke else 0),6 if a.smoke else count,mode)
    reserved=[set(range(s,s+n)) for s,n,_ in panels.values()]
    assert len(set.union(*reserved))==sum(map(len,reserved))
    panel_meta={k:{"seed":v[0],"boards":v[1],"mode":v[2]} for k,v in panels.items()}
    meta={"experiment":"behavior-divergence prefit and strong conservative mirror fitting of broad planning policy profiles",
          "incumbent":ident,"incumbent_architecture":incumbent["architecture"],"incumbent_config":incumbent,
          "incumbent_config_sha256":sha256(cfgpath.read_bytes()).hexdigest(),
          "simulator_sha256":sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
          "graph_sha256":sha256(graph).hexdigest(),
          "pages_revision":check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip(),
          "ruleset":"classic-knight-preroll-v1","strong_opponents":[ident,"graph-imitation","planning"],
          "rules":{"panels":panel_meta,"coverage_seed":a.coverage_seed,"coverage_offset_strict":2000,
                   "coverage_board_count":6 if a.smoke else 108,"coverage_fit_only":True,
                   "coverage_directional_floor":.015,"axes":AXES,"shapes":SHAPES,
                   "focal_seats":4,"opponent_order":"board offset modulo 6",
                   "normal_dice_on_all_panels":True,"strict_fit_floor":-.045,
                   "fit_win_weights":{"mixed":.55,"strict":.25,"mirror":.20},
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
         initargs=(str(a.pages/"runtime"),incumbent,graph)) as pool:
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
        shortlisted=prefit(pool,a,report,incumbent)
        pop=[(n,c) for n,c in population(incumbent) if n in shortlisted]
        mixed=sample("fit_mixed",pop+ref)
        strict=sample("fit_strict",pop+ref)
        mirrors=sample("fit_mirror",pop+ref)
        fit={}
        for n,cfg in pop:
            m=paired(mixed[n],mixed["incumbent"])
            t=paired(strict[n],strict["incumbent"])
            d=paired(mirrors[n],mirrors["incumbent"])
            fit[n]={"mixed":m,"strict":t,"mirror":d,
                    "fitness":.55*m["gain"]+.25*t["gain"]+.20*d["gain"]+.32*min(0.,m["gain"],t["gain"],d["gain"]),
                    "viable":t["gain"]>=-.045 and not any(
                        scores(x[n])["unfinished"] or scores(x["incumbent"])["unfinished"]
                        for x in (mixed,strict,mirrors))}
        n,candidate=max(pop,key=lambda c:(fit[c[0]]["viable"],fit[c[0]]["fitness"],c[0]))
        report.update(selected=n,candidate=candidate,parameters=candidate["parameters"],
                      fit_configs=dict(pop),fit=fit)
        save(a.output,report)
        if not fit[n]["viable"] and not a.smoke:
            report["decision"]="reject: no finalist satisfied the conservative fitting floor"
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
            screen_pass=report["screen_paired"]["gain"]>=.015 and not any(x["unfinished"] for x in report["screen"].values())
            if not a.smoke and not screen_pass:
                report["decision"]="reject: behavior-filtered planning weights missed the champion-based screening threshold"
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
