"""Adversarial league construction on one fold; genome fitting and validation on new boards."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from subprocess import check_output
from time import perf_counter

from planning_maritime_denial import policy as maritime
from planning_robber_resilient_draft import policy as draft
from planning_liquidity_option import policy as liquidity
from planning_winning_offer import policy
from run import simulate
import train_discard_horizon as runner
from train_planning_v2 import paired, scores, save
import validate_strong as standard

CONTROL="planning-robust-evolution-70"
PIN="be57a94d82ebab00aa8c2f4fb9cb51b610ec8737d13ad8601e1ebede90aee13d"
SOURCES={
    "draft":"challengers/139/challenger-139-robber-resilient-draft.json",
    "liquid":"challengers/137/challenger-137-liquidity-option.json",
    "refusal":"challengers/143/challenger-143-maritime-denial.json",
}
FACTORY={"draft":draft,"liquid":liquidity,"refusal":maritime}
TABLES={
    "blocked_growth":("draft","incumbent","graph"),
    "tight_liquidity":("liquid","incumbent","frozen"),
    "costly_refusal":("refusal","incumbent","graph"),
    "combined_specialists":("draft","liquid","refusal"),
}
TABLE_ORDERS={name:tuple(permutations(lineup)) for name,lineup in TABLES.items()}
# Keep one direction for each coherent block. Parent and each single-axis
# child remain controls for the joint second-generation candidate.
ARMS={
    "development":{"buy_value":1.32,"army":1.22,"city_resources":.90},
    "city":{"snake.city":1.24,"city_resources":1.28,"buy_value":.85},
    "space":{"road_value":1.24,"snake.road":1.50,"road_reserve":.87},
    "reserve":{"road_reserve":1.22,"road_value":.89,"city_resources":1.14},
    "portable":{"production":.87,"diversity":1.24,"snake.port":1.45},
}
PANELS={
    "calibration":(16610000,18),
    "fit_hard":(16611000,18), "fit_mixed":(16612000,18),
    "fuse_hard":(16613000,18), "fuse_mixed":(16614000,18),
    "selection_hard":(16615000,24), "selection_mixed":(16616000,42),
    "selection_strict":(16617000,24), "selection_mirror":(16618000,24),
    "screen":(16621000,108),"conservative":(16631000,108),
    "mirror":(16641000,256),"strong":(16651000,756),
}
_BASE=None
_SPECIAL=None


def init(root,control,graph,special):
    global _BASE,_SPECIAL
    _BASE=control; _SPECIAL=special
    runner.policy=policy
    runner.play=play
    runner.init(root,control,graph)


def seat_table(cfg,seed,p,order,table,strict=False):
    lineup=iter(TABLE_ORDERS[table][order])
    seats=[]
    for i in range(4):
        if i==p:
            seats.append(policy(seed*4+i,i,cfg))
            continue
        tag=next(lineup)
        if tag in _SPECIAL:
            b=FACTORY[tag](seed*4+i,i,_SPECIAL[tag])
        elif tag=="incumbent":
            b=policy(seed*4+i,i,_BASE)
        else:
            b=standard.bot(tag,seed,i)
        seats.append(runner.Conservative(b) if strict else b)
    return seats


def play(job):
    name,cfg,seed,order,mode=job
    wins=unfinished=vp=0
    for p in range(4):
        if mode.startswith("league:"):
            _,table=mode.split(":")
            seats=seat_table(cfg,seed,p,order,table)
        else:
            lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[order]
            seats=runner.seats_for(cfg,seed,p,lineup,mode=="conservative")
        g,_=simulate(seed,bots=seats,resource_observers=True)
        wins+=g.winner==p
        unfinished+=g.winner is None
        vp+=g.score(p,True)
    return name,[seed,wins,4,unfinished,vp]


def calibrate(job):
    _,mode,seed,order=job
    return mode,play(("incumbent",_BASE,seed,order,mode))[1]


def mutate(base,*moves):
    cfg=deepcopy(base)
    cfg.pop("experiment",None)
    for m in moves:
        for k,multiplier in ARMS[m].items():
            family,name=k.split(".",1) if "." in k else ("parameters",k)
            p=cfg[family]
            p[name]=round(max(.01,min(4.,p[name]*multiplier)),6)
    policy(3,0,cfg)
    return cfg


def fitness(by_mode,key):
    gains={m:paired(rows[key],rows["incumbent"])["gain"] for m,rows in by_mode.items()}
    # Penalize regressions in any opponent regime instead of specializing
    # solely to the mechanically toughest table.
    score=.5*min(gains.values())+.5*sum(gains.values())/len(gains)
    return {"gains":gains,"fitness":score,"eligible":min(gains.values())>=-.04 and not
            any(x[3] for row in by_mode.values() for k in (key,"incumbent") for x in row[k])}


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--pages",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    start=perf_counter()
    raw=lambda k:(a.pages/"models"/(k+".json")).read_bytes()
    champion=raw(CONTROL)
    assert sha256(champion).hexdigest()==PIN
    control=json.loads(champion)
    roster={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    root=Path(__file__).resolve().parents[2]
    specs={}
    pins={}
    for name,f in SOURCES.items():
        raw_spec=(root/"experiments"/f).read_bytes()
        r=json.loads(raw_spec)
        cfg=r.get("candidate") or r["diagnostic_candidate"]
        assert type(FACTORY[name](9,0,cfg)).__module__==FACTORY[name].__module__
        specs[name]=cfg
        pins[name]=dict(file=f,sha256=sha256(raw_spec).hexdigest())
    spans=[set(range(s,s+n)) for s,n in PANELS.values()]
    assert len(set.union(*spans))==sum(map(len,spans))
    baseline=[("incumbent",control)]
    single={k:mutate(control,k) for k in ARMS}
    meta=dict(experiment="Data-selected adversarial curriculum with separate source selection, joint growth fit, and independent strong validation",
         incumbent=CONTROL,incumbent_architecture=control["architecture"],incumbent_config=control,
         incumbent_config_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),
         simulator_sha256=sha256((root/"simulator.py").read_bytes()).hexdigest(),
         pages_revision=check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip(),
         pages_tree=check_output(["git","-C",str(a.pages),"rev-parse","HEAD:docs"],text=True).strip(),
         ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
         rules=dict(panels=PANELS,arms=ARMS,tables=TABLES,normal_dice=True,focal_seats=4,
                    screen_minimum_gain=.015,mirror_lower_ci_minimum=-.03,primary_minimum_gain=.02,
                    primary_lower_ci_minimum=0,selection_min_regime=-.04),
         specialist_pins=pins,single_configs=single)
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else meta.copy()
    if any(r.get(k)!=v for k,v in meta.items()):raise ValueError("Mismatched run inputs")
    if r.get("decision"):return
    save(a.output,r)
    runner.play=play
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
         initargs=(str(a.pages/"runtime"),control,graph,specs)) as pool:
        def sample(k,models,mode):
            row_key=k+"_boards_raw"
            seed,n=PANELS[k]
            if row_key not in r:
                panel=runner.run(pool,models,seed,n,mode,k+"_partial",a.output,r)
                r[row_key]=panel
                r[k]={m:scores(rows) for m,rows in panel.items()}
                save(a.output,r)
                print(k,{m:scores(rows)["wins"] for m,rows in panel.items()},flush=True)
            return r[row_key]
        if "calibration_boards_raw" not in r:
            seed,n=PANELS["calibration"]
            bands={k:[] for k in (*TABLES,"natural")}
            jobs=[(i,"league:"+m if m in TABLES else "strong",seed+i,i%6)
                  for i in range(n) for m in bands]
            for mode,row in pool.map(calibrate,jobs,chunksize=2):
                bands[mode.split(":")[-1] if ":" in mode else "natural"].append(row)
            r["calibration_boards_raw"]=bands
            r["calibration"]={k:scores(rows) for k,rows in bands.items()}
            assert not any(v["unfinished"] for v in r["calibration"].values())
            r["chosen_table"]=min(TABLES,key=lambda k:(r["calibration"][k]["wins"],k))
            save(a.output,r)
            print("calibration",r["chosen_table"],{m:v["wins"] for m,v in r["calibration"].items()},flush=True)
        hard="league:"+r["chosen_table"]
        fit={m:sample("fit_"+m,list(single.items())+baseline,mode)
             for m,mode in (("hard",hard),("mixed","strong"))}
        first={k:fitness(fit,k) for k in single}
        rank=lambda data,k:(data[k]["eligible"],data[k]["fitness"],k)
        a1,a2,*_=sorted(single,key=lambda k:rank(first,k),reverse=True)
        joint="joint_"+a1+"_"+a2
        genomes={a1:single[a1],a2:single[a2],joint:mutate(control,a1,a2)}
        fuse={m:sample("fuse_"+m,list(genomes.items())+baseline,mode)
              for m,mode in (("hard",hard),("mixed","strong"))}
        second={k:fitness(fuse,k) for k in genomes}
        # Advance the best single-axis control and the proposed cross; the
        # held panel measures if joint fitting adds value over a simpler head.
        fixed=max((a1,a2),key=lambda k:rank(second,k))
        finalists={k:genomes[k] for k in (fixed,joint)}
        r.update(fit_scores=first,fuse_scores=second,finalists=finalists,fixed=fixed,joint=joint)
        held={m:sample("selection_"+m,list(finalists.items())+baseline,mode)
              for m,mode in (("hard",hard),("mixed","strong"),("strict","conservative"),("mirror","mirror"))}
        validation={k:fitness(held,k) for k in finalists}
        eligible=[k for k,z in validation.items() if z["eligible"] and z["gains"]["mixed"]>0 and
                  z["gains"]["hard"]>0 and (k!=joint or z["fitness"]>validation[fixed]["fitness"])]
        selected=max(eligible,key=lambda k:rank(validation,k)) if eligible else None
        diag=max(finalists,key=lambda k:rank(validation,k))
        candidate=finalists[selected] if selected else None
        r.update(selection_fit=validation,selected=selected,candidate=candidate,
                 diagnostic_label=diag,diagnostic_candidate=finalists[diag])
        save(a.output,r)
        if not candidate:
            r["decision"]="reject: no adversarial league genome beat the mixed and selected league controls"
        else:
            r["parameters"]=candidate["parameters"]
            def gate(k,mode):
                panel=sample(k,[("candidate",candidate)]+baseline,mode)
                seed,n=PANELS[k]
                d=runner.describe(panel,seed,n)
                r[k]=d
                save(a.output,r)
                return d["paired"],any(s["unfinished"] for s in d["summary"].values())
            s,u=gate("screen","strong")
            gate("conservative","conservative")
            if s["gain"]<.015 or u:
                r["decision"]="reject: adversarial league missed champion screen"
            else:
                m,u=gate("mirror","mirror")
                if m["ci95"][0]<=-.03 or u:r["decision"]="reject: mirror guardrail"
                else:
                    s,u=gate("strong","strong")
                    r["decision"]="promote" if s["gain"]>=.02 and s["ci95"][0]>0 and not u else "reject: no verified strong gain"
    r["wall_seconds_last_invocation"]=round(perf_counter()-start,2)
    save(a.output,r)
    print(r["decision"],flush=True)


if __name__=="__main__":
    main()
