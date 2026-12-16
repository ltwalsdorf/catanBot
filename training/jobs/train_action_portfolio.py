"""Fit paired full-game fit of independent action portfolios against the exact released champion."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output
from time import perf_counter
from run import simulate
import validate_strong as standard
from planning_action_portfolio import policy,configure
from train_discard_horizon import Conservative,describe
from train_planning_v2 import paired,scores,save

_INCUMBENT=None
def init(root,incumbent,graph):
    global _INCUMBENT
    _INCUMBENT=incumbent
    standard.initialize(incumbent["parameters"],incumbent["parameters"],root,graph)

def seats_for(config,seed,focal,lineup,conservative=False):
    others=iter(lineup); seats=[]
    for seat in range(4):
        if seat==focal:
            seats.append(policy(seed*4+seat,seat,config))
        else:
            k=next(others)
            rival=policy(seed*4+seat,seat,_INCUMBENT) if k=="incumbent" else standard.bot(k,seed,seat)
            seats.append(Conservative(rival) if conservative else rival)
    return seats

def play(job):
    name, config, seed, order, mode = job
    wins=inf=vp=0
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[order]
    for focal in range(4):
        seats=seats_for(config,seed,focal,lineup,mode=="conservative")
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



COMPONENT_PATHS={
    "purchase":"experiments/challengers/075/challenger-75-purchase-choice.json",
    "growth":"experiments/challengers/076/challenger-76-draft-growth.json",
    "clock":"experiments/challengers/078/challenger-78-robber-clock.json",
}

def components():
    root=Path(__file__).resolve().parents[2]
    return {k:json.loads((root/v).read_text())["candidate"] for k,v in COMPONENT_PATHS.items()}

def population(base,parts):
    for name,pick in (
        ("clock-only",("clock",)),("purchase-only",("purchase",)),("growth-only",("growth",)),
        ("clock-and-purchase",("clock","purchase")),("clock-and-growth",("clock","growth")),
        ("purchase-and-growth",("purchase","growth")),("all-heads",("clock","purchase","growth"))):
        cfg=dict(base)
        if "growth" in pick:
            for k in ("parameters","snake"):
                cfg[k]=parts["growth"][k]
        if "clock" in pick or "purchase" in pick:
            opts={"clock":parts["clock"]["robber_clock"] if "clock" in pick else None,
                  "purchase":parts["purchase"]["purchase_choice"] if "purchase" in pick else None}
            configure(opts)
            cfg.update(architecture="planning-action-portfolio-v1",action_portfolio=opts)
        yield name,cfg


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
    parts=components()
    graph=(a.pages/catalog["graph-imitation"]["path"]).read_bytes()
    panels={}
    for name,seed,count,mode in (
        ("fit_mixed",10011000,42,"strong"),("fit_strict",10013000,42,"conservative"),
        ("fit_mirror",10015000,30,"mirror"),
        ("screen",10021000,108,"strong"),("conservative",10031000,108,"conservative"),
        ("mirror",10041000,256,"mirror"),("strong",10051000,756,"strong")):
        panels[name]=(seed+(500000 if a.smoke else 0),6 if a.smoke else count,mode)
    reserved=[set(range(s,s+n)) for s,n,_ in panels.values()]
    assert len(set.union(*reserved))==sum(map(len,reserved))
    panel_meta={k:{"seed":v[0],"boards":v[1],"mode":v[2]} for k,v in panels.items()}
    meta={"experiment":"frozen head combinations: robber timing, purchase selection, and draft growth",
          "incumbent":ident,"incumbent_architecture":incumbent["architecture"],"incumbent_config":incumbent,
          "incumbent_config_sha256":sha256(cfgpath.read_bytes()).hexdigest(),
          "component_sources":{k:{"path":str(p),"sha256":sha256((Path(__file__).resolve().parents[2] / 'experiments').joinpath(Path(p).relative_to("experiments")).read_bytes()).hexdigest()} for k,p in COMPONENT_PATHS.items()},
          "simulator_sha256":sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
          "graph_sha256":sha256(graph).hexdigest(),
          "pages_revision":check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip(),
          "ruleset":"classic-knight-preroll-v1","strong_opponents":[ident,"graph-imitation","planning"],
          "rules":{"panels":panel_meta,
                   "focal_seats":4,"opponent_order":"board offset modulo 6",
                   "normal_dice_on_all_panels":True,"strict_fit_floor":-.045,
                   "fit_win_weights":{"mixed":.52,"strict":.30,"mirror":.18},"fit_worst_regime_penalty":.20,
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
        pop=list(population(incumbent,parts))
        mixed=sample("fit_mixed",pop+ref)
        strict=sample("fit_strict",pop+ref)
        mirror=sample("fit_mirror",pop+ref)
        fit={}
        for n,cfg in pop:
            m=paired(mixed[n],mixed["incumbent"])
            t=paired(strict[n],strict["incumbent"])
            z=paired(mirror[n],mirror["incumbent"])
            reg=min(0.,m["gain"],t["gain"],z["gain"])
            fit[n]={"mixed":m,"strict":t,"mirror":z,
                    "fitness":.52*m["gain"]+.30*t["gain"]+.18*z["gain"]+.20*reg,
                    "viable":t["gain"]>=-.045 and z["gain"]>=-.07 and not any(
                        scores(x[n])["unfinished"] or scores(x["incumbent"])["unfinished"]
                        for x in (mixed,strict,mirror))}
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
                report["decision"]="reject: action portfolio missed the champion-based screening threshold"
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
