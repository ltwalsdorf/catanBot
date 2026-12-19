"""Compare city placement with and without modeling endogenous robber exposure."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from board import TOUCHES
from planning_city_resilience import levels, forecast
from simulator import Action
from train_competing_project_rank import dice, memory, prior, sampled_future, source, write_raw
from train_expert_disagreement import locked
from train_planning_v2 import save

SEED = 40947000
TAPES = {"fit": 5, "hold": 8}
HORIZON = 8


def city_features(v, a):
    site = a.args[0]
    tiles = [t for t in TOUCHES[site] if v.board.numbers[t]]
    all_levels = levels(v.board, v.buildings)
    pips = {t: 6 - abs(7 - v.board.numbers[t]) for t in tiles}
    raw = sum(pips.values()) / 15
    pressure = [sum(pips[t]*(all_levels[t][v.seat]+1) for t in tiles if
                    all_levels[t][j]==0) / 30 for j in range(4) if j != v.seat]
    score_order = sorted((j for j in range(4) if j != v.seat),
                         key=lambda j: (-v.scores[j], (j-v.seat)%4))
    friends = dict(zip((j for j in range(4) if j != v.seat),pressure,strict=True))
    return [raw, *forecast(v,a), *[friends[j] for j in score_order],
            sum(pips[t] for t in tiles if t==v.robber)/5]


def capture(bot,v,a,step):
    if v.phase != "main" or a.kind != "city" or max(v.scores) >= 9:
        return None
    if bot.score(v,a) >= 100:
        return None
    fa = city_features(v,a)
    opts = []
    for b in v.actions:
        if b.kind != "city" or b==a:
            continue
        gap = bot.score(v,a)-bot.score(v,b)
        if not 0<=gap<=7:
            continue
        fb = city_features(v,b)
        diff = [y-x for x,y in zip(fa,fb,strict=True)]
        if not any(abs(d)>.08 for d in diff[6:]):
            continue
        opts.append((gap,b.args[0],diff))
    if not opts:
        return None
    gap,site,diff = min(opts)
    return dict(step=step,turn=v.turn,sites=[a.args[0],site],
                x=[1,gap/7,v.scores[v.seat]/10,max(v.scores)/10,*diff])


def trace(r,expected=None):
    s = source(*(r[k] for k in ("seed","order","seat","strict")))
    for step in range(20000):
        if s.game.winner is not None:
            if expected is None:
                return None,s
            break
        bot,v = s.decision()
        was = locked(bot)
        a = bot.choose(v)
        if v.seat == r["seat"] and not was and not locked(bot):
            p = capture(bot,v,a,step)
            if p is not None:
                if expected is not None and p != expected:
                    raise ValueError("Replay mismatch")
                return p,s
        s.advance(a)
    raise ValueError("Unfinished source or missing fork")


def collect(job):
    r = dict(zip(("seed","order","seat","strict"),job,strict=True))
    p,_ = trace(r)
    return {**r,"position":p}


def branch(s,site,key,seat):
    sim = deepcopy(s,memory(s))
    g = sim.game
    g.dice = dice(key ^ 0x59DA4)
    sampled_future(g,key ^ 0x5619)
    m = Action("city",(site,))
    g.validate(m)
    sim.advance(m)
    first = g.turn
    hits = rolls = 0
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner == seat),hits,rolls]
        bot,v = sim.decision()
        m = bot.choose(v)
        if m.kind=="roll" and first <= v.turn < first+HORIZON:
            rolls += 1
            hits += v.robber in TOUCHES[site]
        sim.advance(m)
    raise ValueError("Unfinished branch")


def label(args):
    r,n = args
    p,s = trace(r,r["position"])
    un = ((r["seed"]*8+2*r["seat"]+r["strict"])*20000+p["step"])*16
    keys = list(range(un,un+n))
    return {**r,"keys":keys,"outcomes":[[branch(s,site,k,r["seat"]) for site in p["sites"]] for k in keys]}


def fit(rows):
    x = np.asarray([r["position"]["x"] for r in rows])
    y = np.asarray([[np.mean([b[0]-a[0] for a,b in r["outcomes"]]),
        np.mean([((a[1]-b[1])/HORIZON) for a,b in r["outcomes"]])] for r in rows])
    def ridge(z,h):
        return np.linalg.solve(z.T@z+3*np.eye(z.shape[1]),z.T@h).tolist()
    return dict(static=ridge(x[:,:10],y[:,0]),terminal=ridge(x,y[:,0]),
                exposure=ridge(x,y[:,1]))


def metrics(rows,model):
    out={}
    for strict in (False,True):
        c = Counter()
        for r in rows:
            if r["strict"]!=strict:
                continue
            c["menus"] += 1
            x = r["position"]["x"]
            z = float(np.dot(x,model["terminal"]))
            picks = dict(anchor=0,always=1,static=int(np.dot(x[:10],model["static"])>=.035),
                         terminal=int(z>=.035),auxiliary=int(z+.12*np.dot(x,model["exposure"])>=.035))
            c["auxiliary_edits"] += picks["auxiliary"]
            c["auxiliary_disagreements"] += picks["auxiliary"] != picks["terminal"]
            c["terminal_disagreements"] += picks["terminal"] != picks["static"]
            for pair in r["outcomes"]:
                c["games"] += 1
                for k,j in picks.items():
                    win,hits,rolls = pair[j]
                    c[k] += win
                    c[k+"_hits"] += hits
                    c[k+"_rolls"] += rolls
        out[str(int(strict))]=dict(c)
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--boards",type=int,default=72)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<=600 or a.boards%6:
        p.error("Use complete order blocks")
    docs=Path("docs")
    cat={k["id"]:k for k in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=prior.PIN:
        raise ValueError("Wrong champion")
    report=dict(seed=a.seed,boards=a.boards,coverage={},hashes={},passed=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins={k:sha256(z).hexdigest() for k,z in dict(champion=champ,graph=graph,
                      simulator=Path("simulator.py").read_bytes(),job=Path(__file__).read_bytes()).items()})
    def raw(k,rows):
        report["hashes"][k]=write_raw(a.output.with_suffix(f".{k}.json.gz"),rows)
    model=None
    with ProcessPoolExecutor(a.workers,initializer=prior.base.init,
                             initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for split,off in (("fit",0),("hold",2000)):
            jobs=[(a.seed+off+i,i%6,s,b) for i in range(a.boards) for s in range(4) for b in (False,True)]
            rows=list(pool.map(collect,jobs,chunksize=4))
            raw(split+".census",rows)
            groups=[[r for r in rows if r["strict"]==b and r["position"]] for b in (False,True)]
            report["coverage"][split]=list(map(len,groups))
            print(split,report["coverage"][split],flush=True)
            if min(map(len,groups))<12 or (split=="hold" and model is None):
                continue
            # Spread chosen prefixes over all covered boards without conditioning on outcomes.
            cap=28 if split=="fit" else 24
            selected=[g[i*len(g)//min(cap,len(g))] for g in groups for i in range(min(cap,len(g)))]
            labeled=list(pool.map(label,((r,TAPES[split]) for r in selected)))
            raw(split,labeled)
            if split=="fit":
                model=fit(labeled)
                path=a.output.with_suffix(".model.json")
                save(path,model)
                report["model_sha256"]=sha256(path.read_bytes()).hexdigest()
            report[split]=metrics(labeled,model)
            if split=="hold":
                report["passed"]=all(g["auxiliary_disagreements"]>=4 and
                    g["auxiliary"]>max(g[k] for k in ("anchor","always","static","terminal"))
                    for g in report[split].values())
    save(a.output,report)
    print(report.get("hold",{}),report["passed"],flush=True)


if __name__=="__main__":
    main()
