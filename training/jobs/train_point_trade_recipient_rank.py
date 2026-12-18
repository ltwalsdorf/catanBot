"""Fit a public-context recipient ranker on paired exact-price trade continuations."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import gzip
import json
from pathlib import Path
from statistics import mean
from subprocess import check_output

import numpy as np
from simulator import Action
from collect_future_world_teacher import sampled_future
from train_distinct_turn_plans import memory
from train_expert_disagreement import locked
from train_planning_v2 import ci, save
import census_point_trade_recipient as src

SEED = 39147000
PIN = "85893d66804d4201648b95cf19aaacd2db1082976a527f77266bf3757fdb37c2"
TAPES = {"fit": 4, "hold": 6}
CAP = {"fit": 24, "hold": 18}
MARGIN = .04


def serial(o):
    return json.loads(json.dumps(o))


def select(rows, fold):
    """Greedy quotas allocate seats, orders and boards without any outcome access."""
    chosen, used = [], set()
    for strict in (False, True):
        boards = Counter()
        for d in ("lower", "higher"):
            seats, orders = Counter(), Counter()
            pool = [r for r in rows if r["strict"] == strict and d in r["menus"]]
            for _ in range(CAP[fold]):
                r = min((r for r in pool if (r["seed"],r["seat"],strict) not in used),
                        key=lambda z:(boards[z["seed"]], seats[z["seat"]]+orders[z["order"]],
                                      sha256(f'{SEED}/{fold}/{d}/{z["seed"]}/{z["seat"]}'.encode()).digest()))
                used.add((r["seed"],r["seat"],strict))
                boards[r["seed"]] += 1
                seats[r["seat"]] += 1
                orders[r["order"]] += 1
                chosen.append((fold,d,r))
    return chosen


def branch(sim, a, key, seat):
    s = deepcopy(sim, memory(sim))
    g = s.game
    g.dice = src.p.prior.dice(key ^ 0x734A61)
    sampled_future(g, key ^ 0x442CBA)
    turn = g.turn
    target,give,take = a.args
    g.validate(a)
    s.advance(a)
    exact = amended = built = False
    for _ in range(24):
        if g.offer is None or g.winner is not None:
            break
        off = len(g.events)
        bot,v = s.decision()
        s.advance(bot.choose(v))
        for e in g.events[off:]:
            if e.kind == "trade":
                o = e.data[0]
                exact |= (o.maker,o.target,o.give,o.take) == (seat,target,give,take)
                amended |= not exact
    else:
        raise RuntimeError("First negotiation did not close")
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat), int(exact), int(amended), int(built),g.turn]
        bot,v = s.decision()
        b = bot.choose(v)
        if v.turn == turn and v.seat == seat and b.kind in ("city","settlement"):
            built = True
        s.advance(b)
    raise RuntimeError("Nonterminal branch")


def features(q, seat):
    a,b = q["anchor"],q["alternate"]
    scores, sizes = q["scores"],q["hand_sizes"]
    return [(sizes[b]-sizes[a])/5, (sizes[b]+sizes[a])/16,
            ((b-seat)%4-(a-seat)%4)/2, (scores[b]-scores[a])/3,
            q["turn"]/80,int("city" in q["goals"]),sum(q["take"])-1]


def replay(job):
    fold,d,r = job
    q = r["menus"][d]
    seed,order,seat,strict = (r[k] for k in ("seed","order","seat","strict"))
    s = src.c.source(seed,order,seat,strict)
    for i in range(q["step"]+1):
        bot,v = s.decision()
        was = locked(bot)
        a = bot.choose(v)
        if i != q["step"]:
            s.advance(a)
    current = src.menu(v,a)
    if (v.seat != seat or was or locked(bot) or current is None
        or serial(dict(current,step=i)) != q):
        raise ValueError("Exact archived menu failed to replay")
    alt = Action("offer",(q["alternate"],*a.args[1:]))
    keys = [((SEED-seed+20000)*32+seat*8+t)*2+int(strict) for t in range(TAPES[fold])]
    return dict(seed=seed,order=order,seat=seat,strict=strict,direction=d,step=i,x=features(q,seat),keys=keys,
                pairs=[[branch(s,m,k,seat) for m in (a,alt)] for k in keys])


def group(r):
    return ("strict" if r["strict"] else "ordinary")+"/"+r["direction"]


def target(r):
    return mean(b[0]-a[0] for a,b in r["pairs"])


def fit(rows):
    groups = sorted({group(r) for r in rows})
    base = {g:mean(target(r) for r in rows if group(r)==g) for g in groups}
    centers = {g:np.mean([r["x"] for r in rows if group(r)==g],axis=0).tolist() for g in groups}
    x = np.asarray([np.asarray(r["x"])-centers[group(r)] for r in rows])
    y = np.asarray([target(r)-base[group(r)] for r in rows])
    w = np.linalg.solve(x.T@x+8*np.eye(x.shape[1]),x.T@y)
    return dict(base=base, centers=centers, weights=w.tolist(), margin=MARGIN)


def score(r, model):
    g = group(r)
    base = model["base"][g]
    return base, float(base+np.dot(np.asarray(r["x"])-model["centers"][g],model["weights"]))


def summarize(rows, model):
    results = {}
    for strict in (False,True):
        panel = [r for r in rows if r["strict"]==strict]
        anchor,always,base,learned = [0]*4
        closures, builds, edits = [0,0],[0,0],[0,0]
        board = defaultdict(list)
        bydir = defaultdict(Counter)
        for r in panel:
            h,p = score(r,model)
            use,ctx = int(h>MARGIN),int(p>MARGIN)
            edits[0] += use
            edits[1] += ctx
            for a,b in r["pairs"]:
                u,z = (a,b)[use],(a,b)[ctx]
                anchor+=a[0]; always+=b[0]; base+=u[0]; learned+=z[0]
                closures[0]+=a[1];closures[1]+=b[1]
                builds[0]+=a[3];builds[1]+=b[3]
                board[r["seed"]].append(z[0]-a[0])
                bydir[r["direction"]].update(n=1,anchor=a[0],alternate=b[0],base=u[0],ranker=z[0])
        results["strict" if strict else "ordinary"] = dict(
            n=sum(len(r["pairs"]) for r in panel), anchor=anchor,always=always,base=base,ranker=learned,
            exact_closures=closures, point_builds=builds, edits=edits,
            ranker_board_ci95=ci([mean(x) for x in board.values()]), by_direction=dict(bydir))
    return results


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=7)
    args = p.parse_args()
    census = Path("experiments/challengers/371/paired.census.json.gz").read_bytes()
    if sha256(census).hexdigest()!=PIN:
        raise ValueError("Census hash changed")
    census = json.loads(gzip.decompress(census))
    d = Path("docs")
    cat = {r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    champ,graph = [(d/cat[k]["path"]).read_bytes() for k in (src.p.prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=src.p.prior.PIN:
        raise ValueError("Incorrect incumbent")
    results,hashes = {},{}
    with ProcessPoolExecutor(args.workers,initializer=src.p.prior.init,
                             initargs=(str(d/"runtime"),json.loads(champ),graph)) as pool:
        for fold in ("fit","hold"):
            rows = []
            for row in pool.map(replay,select(census[fold],fold),chunksize=1):
                rows.append(row)
                if len(rows)%24==0:
                    print(fold,len(rows),flush=True)
            hashes[fold] = src.c.write_raw(args.output.with_suffix(f".{fold}.json.gz"),rows)
            if fold=="fit":
                model = fit(rows)
                save(args.output.with_suffix(".model.json"),model)
            results[fold] = summarize(rows,model)
    o,s = results["hold"]["ordinary"],results["hold"]["strict"]
    passed = o["ranker"]>max(o["base"],o["anchor"]) and o["ranker_board_ci95"][0]>0 and s["ranker"]>=max(s["base"],s["anchor"])
    save(args.output,dict(seed=SEED,source_census_sha256=PIN,base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                         tapes=TAPES,caps=CAP,data_sha256=hashes,results=results,diagnostic_pass=passed))
    print(results, "pass:",passed,flush=True)


if __name__=="__main__":
    main()
