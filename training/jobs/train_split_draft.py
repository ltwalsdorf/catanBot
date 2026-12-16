"""Paired full-game fit of split setup goals vs equally trained shared goals."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from subprocess import check_output

from audit_port_bridge import summary
from fit_dense_value import CONTROL, PIN
from planning_split_draft import ARCH, STRENGTHS, policy
from run import Simulation
from train_planning_v2 import paired, save, scores
import train_discard_horizon as core
import validate_strong as standard

GRID = tuple(product(STRENGTHS, repeat=2))
PANELS = dict(fit_mixed=(18251000, 36, "strong"), fit_strict=(18252000, 24, "conservative"),
              screen=(18261000, 108, "strong"), conservative=(18271000, 108, "conservative"),
              mirror=(18281000, 256, "mirror"), strong=(18291000, 756, "strong"))


def init(root, incumbent, graph):
    core.policy = policy
    core.init(root, incumbent, graph)


def model(c, x, y):
    if x == y == 0:
        return c
    return {**c, "architecture": ARCH, "split_draft": [x, y]}


def key(x, y):
    return "incumbent" if x == y == 0 else f"{x}:{y}"


def fit(mixed, strict):
    effects = {}
    for x, y in GRID:
        n = key(x, y)
        vals = []
        for rows in (mixed, strict):
            a, b = rows[n], rows["incumbent"]
            assert [r[0] for r in a] == [r[0] for r in b]
            assert all(r[2] == 4 and r[3] == 0 for r in a)
            games = 4*len(a)
            vals.append((sum(r[1]-s[1]+.018*(r[4]-s[4]) for r, s in zip(a,b))/games))
        # Regularize away from noisy larger two-phase perturbations.
        effects[n] = dict(mixed=vals[0], strict=vals[1],
                          objective=.75*vals[0]+.25*vals[1]-.003*(x*x+y*y))
    ordered = sorted(GRID, key=lambda xy: (-effects[key(*xy)]["objective"],
                                          sum(abs(t) for t in xy), xy))
    return ordered[0], next(xy for xy in ordered if xy[0] == xy[1]), effects


def probe(cfg, c, job):
    mode, i, seed, p = job
    lineup = ("incumbent",)*3 if mode == "mirror" else standard.ORDERS[i%6]
    rows = []
    for label, m in cfg:
        sim = Simulation(seed, core.seats_for(m,seed,p,lineup,mode=="strict"), resource_observers=True)
        g = sim.game; draft=[]; proofs = 0
        for _ in range(20000):
            if g.winner is not None: break
            bot, v = sim.decision()
            a = bot.choose(v)
            if v.seat == p:
                if v.phase == "setup_settlement":
                    assert a in v.actions
                    pick = getattr(bot, "draft_pick", None)
                    if pick is not None:
                        assert pick == (len(draft),m["split_draft"][len(draft)],a)
                    draft.append(a.args[0])
                if bot.last_certificate or bot.last_winning_quote:
                    assert getattr(bot, "draft_pick", None) is None
                    proofs += 1
            sim.advance(a)
        assert g.winner is not None and len(draft) == 2
        rows.append(dict(won=int(g.winner==p),draft=draft,proofs=proofs,**summary(g,p)))
    return [seed,p,i%6,rows]


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--pages", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    raw = (args.pages/"models"/(CONTROL+".json")).read_bytes()
    assert sha256(raw).hexdigest()==PIN
    c=json.loads(raw)
    cat={b["id"]:b for b in json.loads((args.pages/"bots.json").read_text())}
    graph=(args.pages/cat["graph-imitation"]["path"]).read_bytes()
    grid={key(*xy):model(c,*xy) for xy in GRID}
    meta=dict(experiment=163,objective="Specialize city engine vs balanced portfolios separately per snake draft pick",
        incumbent=CONTROL,incumbent_config=c,incumbent_config_sha256=PIN,
        graph_sha256=sha256(graph).hexdigest(), simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=PANELS, configs=grid)
    meta=json.loads(json.dumps(meta))
    r=json.loads(args.output.read_text()) if args.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision"):return
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init,
                             initargs=(str(args.pages/"runtime"),c,graph)) as pool:
        def sample(k, configs):
            seed,n,mode=PANELS[k]; raw_key=k+"_raw"
            if raw_key not in r:
                r[raw_key]=core.run(pool,list(configs.items()),seed,n,mode,k+"_partial",args.output,r)
                r[k]={h:scores(v) for h,v in r[raw_key].items()}
                save(args.output,r)
                print(k,{h:v["wins"] for h,v in r[k].items()},flush=True)
            return r[raw_key]
        left,right,effects=fit(sample("fit_mixed",grid),sample("fit_strict",grid))
        candidate=grid[key(*left)]; pooled=grid[key(*right)]
        r.update(split_choice=left,pooled_choice=right,effects=effects,diagnostic_candidate=candidate,
                 pooled_candidate=pooled,candidate=None)
        save(args.output,r)
        print("chosen split / shared",left,right,flush=True)
        # Estimate deployment value with the matched shared ablation as well as the incumbent.
        if left!=right and effects[key(*left)]["objective"]>effects[key(*right)]["objective"]+.002:
            for k in ("screen","conservative","mirror","strong"):
                configs={"candidate":candidate,"incumbent":c}
                if k in ("screen","conservative") and pooled!=c:configs["shared"]=pooled
                rows=sample(k,configs)
                seed,n,_=PANELS[k]
                r[k]=core.describe({key:rows[key] for key in ("candidate","incumbent")},seed,n)
                if "shared" in rows:r[k]["vs_shared"]=paired(rows["candidate"],rows["shared"])
                save(args.output,r)
                d=r[k]["paired"]; u=any(x["unfinished"] for x in r[k]["summary"].values())
                if k=="screen":r["screen_failed"]=(u or d["gain"]<.015 or r[k].get("vs_shared",d)["gain"]<=0)
                if k=="conservative" and r["screen_failed"]:
                    r["decision"]="reject: screen or matched shared control";break
                if k=="mirror" and (u or d["ci95"][0]<=-.03):
                    r["decision"]="reject: mirror guardrail";break
                if k=="strong":
                    r["decision"]="promote" if not u and d["gain"]>=.02 and d["ci95"][0]>0 else "reject: strong validation"
                    if r["decision"]=="promote":r["candidate"]=candidate
        else:
            r["decision"]="reject: independent pick strengths did not meaningfully beat shared tuning"
        a=left if left!=(0,0) else max((xy for xy in GRID if xy[0]!=xy[1]),key=lambda xy:effects[key(*xy)]["objective"])
        chosen=grid[key(*a)]
        r["diagnostic_candidate"]=chosen
        r["audit_profile"]=a
        r["audit"]={}
        for j,mode in enumerate(("mixed","strict","mirror")):
            jobs=[(mode,i,18301000+100*j+i,p) for i in range(12) for p in range(4)]
            names=[("split",chosen),("incumbent",c),("shared",pooled)]
            rows=list(pool.map(partial(probe,names,c),jobs,chunksize=2))
            metrics=[Counter(),Counter(),Counter()]
            for _,_,_,games in rows:
                for metrics_i,outcome in zip(metrics,games):
                    metrics_i.update({k:v for k,v in outcome.items() if isinstance(v,int)})
            diffs={f"vs_{label}":[sum(g[0]["draft"][s]!=g[idx]["draft"][s] for _,_,_,g in rows)
                   for s in range(2)] for idx,label in ((1,"incumbent"),(2,"shared"))}
            r["audit"][mode]=dict(arms=[dict(x) for x in metrics],draft_changes=diffs,rows=rows)
            print(mode,diffs,[x["won"] for x in metrics],flush=True)
    save(args.output,r)
    print(r["decision"],flush=True)


if __name__=="__main__":
    main()
