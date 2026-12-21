"""Paired incoming offers: value of funding a currently reachable point recipe."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

import numpy as np

from board import INCIDENT, settlement_site_open
from simulator import Action, COSTS
import train_coverage_first_rank as core
from train_expert_disagreement import locked
from train_incoming_response_rank import realize
from train_menu_relative_rank import KEYS, tapes
from train_offer_public_race_rank import setup
from train_planning_v2 import save
from train_recent_pooled_economic_rank import dice, memory, sampled_future

SEED = 50547000
BOARDS = 84
QUOTA = {"fit": 7, "hold": 6}
TAPES = {"fit": 6, "hold": 8}
STAGES = ("near", "funded")
MARGIN = .045


def site_counts(view):
    p = view.seat
    buildings = view.buildings
    cities = (buildings.count((p, 1)) if buildings.count((p, 2)) < 4 else 0)
    settlements = (sum(settlement_site_open(buildings, i) and
                       any(view.roads[e] == p for e in edges)
                       for i, edges in enumerate(INCIDENT))
                   if buildings.count((p, 1)) < 5 else 0)
    return cities, settlements


def missing(hand, recipe):
    return sum(max(0, c - h) for c, h in zip(recipe, hand, strict=True))


def menu(bot, view, a, step, seen):
    if (view.offer is None or view.offer.maker != view.turn % 4 or
        not 3 <= view.scores[view.seat] <= 8):
        return {}
    rows = realize(bot, view, a, {}, step)
    if not rows:
        return {}
    direction, row = next(iter(rows.items()))
    own = tuple(view.hand)
    q = view.offer
    after = tuple(h + g - t for h, g, t in zip(own, q.give, q.take, strict=True))
    assert min(after) >= 0
    sites = site_counts(view)
    pairs = [[missing(h, COSTS[k]) for h in (own, after)] if n else [99, 99]
             for k, n in zip(("city", "settlement"), sites, strict=True)]
    # Isolate receiving the final missing card(s) for a currently reachable project.
    before = min(x[0] for x in pairs)
    post = min(x[1] for x in pairs)
    if not 0 <= post < before <= 4 or post > 1:
        return {}
    st = "funded" if post == 0 else "near"
    key = st + ":" + direction
    if key in seen:
        return {}
    sign = -1 if a.kind == "accept" else 1
    detail = [sign * int(post == 0), sign * (before-post)/4,
              *(sign * int(x[0] > x[1] == 0) for x in pairs),
              *(min(4, n)/4 for n in sites),
              sign * (int(sum(after) > 7) - int(sum(own) > 7)),
              ((view.seat - q.maker) % 4)/3]
    return {key: {**row, "key": key, "stage": st, "sites": list(sites), "missing": pairs,
                  "x": [1, *row["x"]], "funding": detail}}


def trace(keys, target=None):
    s = core.source(*keys)
    found = {}
    for i in range(20000):
        if s.game.winner is not None:
            if target is not None:
                raise ValueError("Source terminated before offer")
            return {**dict(zip(KEYS, keys, strict=True)), "menus": found}
        bot, v = s.decision()
        guard = locked(bot)
        a = bot.choose(v)
        if v.seat == keys[2] and not guard and not locked(bot):
            offers = menu(bot, v, a, i, found if target is None else {})
            if target is not None and i == target["step"]:
                if offers.get(target["key"]) != target:
                    raise ValueError("Exact offer replay mismatch")
                return s, v, a
            found.update(offers)
        s.advance(a)
    raise ValueError("Unfinished source")


def continuation(sim, action, tape, p, m):
    s = deepcopy(sim, memory(sim))
    g = s.game
    g.dice = dice(tape ^ 0x316991)
    sampled_future(g, tape ^ 0x316DE08)
    own_turn = g.turn + (p-m) % 4
    maker_turn = g.turn
    own = maker = trade = 0
    first = True
    negotiating = True
    g.validate(action)
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner == p), g.turn, trade, own, maker, int(g.turn >= own_turn)]
        if not first:
            bot, v = s.decision()
            action = bot.choose(v)
        first = False
        offset, now = len(g.events), g.turn
        s.advance(action)
        for event in g.events[offset:]:
            if negotiating and event.kind == "trade":
                q = event.data[0]
                trade |= int({q.target,q.maker} == {p,m})
            if event.kind == "build" and event.data[1] in ("settlement","city"):
                own |= int(event.data[0] == p and now == own_turn)
                maker |= int(event.data[0] == m and now == maker_turn)
        negotiating &= g.offer is not None
    raise ValueError("Unfinished label")


def label(task):
    r, n = task
    q = r["position"]
    s, v, a = trace(tuple(r[k] for k in KEYS), q)
    b = Action(q["actions"][1][0])
    assert b in v.actions
    ts = tapes(r, n)
    return {**r, "position": {**q, "tapes": ts, "runs": [
        [continuation(s,z,t,r["seat"],q["offer"][0]) for z in (a,b)] for t in ts]}}


def select(rows, fold):
    selected = []
    coverage = {}
    for strict in (False, True):
        candidates = [(r,q) for r in rows if r["strict"] == strict for q in r["menus"].values()]
        count = {st: len({r["seed"] for r,q in candidates if q["stage"] == st}) for st in STAGES}
        coverage[str(int(strict))] = count
        used = set()
        for st in sorted(STAGES, key=lambda k: (count[k],k)):
            balance = Counter()
            for _ in range(QUOTA[fold]):
                pool = [(r,q) for r,q in candidates if q["stage"] == st and r["seed"] not in used]
                if not pool:
                    break
                def priority(pair):
                    r,q = pair
                    return (balance[q["key"]], balance["seat",r["seat"]] + balance["order",r["order"]],
                            sha256(f"{r['seed']}/{r['seat']}/{q['step']}".encode()).digest())
                r,q = min(pool, key=priority)
                used.add(r["seed"])
                balance.update([q["key"],("seat",r["seat"]),("order",r["order"])])
                selected.append({**{k:r[k] for k in KEYS}, "position":q})
    return coverage, selected if len(selected) == 4*QUOTA[fold] else []


def fit(rows):
    p = [z["position"] for z in rows]
    y = np.array([np.mean([b[0]-a[0] for a,b in q["runs"]]) for q in p])
    result = {}
    for rich in (False, True):
        x = np.asarray([q["x"] + (q["funding"] if rich else []) for q in p])
        scale = np.maximum(.15, np.sqrt(np.mean(x*x, axis=0)))
        u = x / scale
        w = np.linalg.solve(u.T@u/len(u)+.65*np.eye(u.shape[1]), u.T@y/len(u))
        result["recipe" if rich else "base"] = [scale.tolist(), w.tolist()]
    return result


def measure(rows, fit):
    out = {}
    for strict in (False,True):
        p = [r["position"] for r in rows if r["strict"] == strict]
        def score(q, rich):
            x = q["x"] + (q["funding"] if rich else [])
            s,w = fit["recipe" if rich else "base"]
            return float(np.asarray(x)/s@w)
        recipe = [score(q,True)>=MARGIN for q in p]
        base = [score(q,False)>=MARGIN for q in p]
        matched = set(sorted(range(len(p)), key=lambda i:(-score(p[i],False),i))[:sum(recipe)])
        c = Counter(menus=len(p), tapes=sum(len(q["runs"]) for q in p),
                    differing=sum(b != (i in matched) for i,b in enumerate(recipe)))
        for i,q in enumerate(p):
            for name,ix in zip(("natural","alternate","base","matched","recipe"),
                               (0,1,int(base[i]),int(i in matched),int(recipe[i])),strict=True):
                c[name+"_edits"] += ix
                for r in q["runs"]:
                    w,_,trade,own,maker,reached = r[ix]
                    c[name] += w
                    c[name+"_trade"] += trade
                    c[name+"_own"] += own
                    c[name+"_maker"] += maker
                    c[name+"_reached"] += reached
        out[str(int(strict))] = dict(c)
    return out


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a = ap.parse_args()
    p = a.output
    init,pins = setup()
    pins["source"] = sha256(Path(__file__).read_bytes()).hexdigest()
    report = dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  pins=pins, seed=SEED, boards=BOARDS, quota=QUOTA, tapes=TAPES,
                  files={}, coverage={}, gate=False)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            jobs = [(SEED+2000*(fold=="hold")+i,i%6,p,s) for i in range(BOARDS)
                    for p in range(4) for s in (False,True)]
            rows = list(pool.map(trace,jobs,chunksize=2))
            report["files"][fold+"_census"] = core.write_raw(p.with_suffix(f".{fold}-census.json.gz"),rows)
            coverage,sample = select(rows,fold)
            report["coverage"][fold] = coverage
            print(fold,coverage,"selected",len(sample),flush=True)
            if not sample:
                report["decision"] = f"{fold}: insufficient board-disjoint legal trade coverage"
                break
            labeled = list(pool.map(label,((z,TAPES[fold]) for z in sample),chunksize=1))
            report["files"][fold+"_labels"] = core.write_raw(p.with_suffix(f".{fold}-labels.json.gz"),labeled)
            if fold == "fit":
                model = fit(labeled)
                save(p.with_suffix(".model.json"),model)
                report["files"]["model"] = sha256(p.with_suffix(".model.json").read_bytes()).hexdigest()
            report[fold] = measure(labeled,model)
            print(fold,report[fold],flush=True)
            if fold == "hold":
                report["gate"] = all(c["differing"]>=2 and
                    c["recipe"] >= max(c[k] for k in ("natural","alternate","base","matched"))+2
                    for c in report[fold].values())
                report["decision"] = "Queue fresh full-game comparison" if report["gate"] else "Do not advance from diagnostic"
        save(p,report)


if __name__ == "__main__":
    main()
