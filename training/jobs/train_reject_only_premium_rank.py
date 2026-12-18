"""Fit a counteroffer ranker without altering any incumbent accepts or counters."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

import train_substitute_counter_rank as core

BAND = 35647000
CAP = {"fit": 64, "hold": 48}
BOARDS = 54
ARMS = ("reject", "neutral", "premium", "neutral_rank", "terminal", "card_value")


def schedule(seed):
    return {part: [(seed + offset + i, i % 6, s, strict)
                   for i in range(BOARDS) for s in range(4) for strict in (False, True)]
            for part, offset in (("fit", 0), ("hold", 2000))}


def census(job):
    r = core.census(job)
    r["slots"] = {k: v for k, v in r["slots"].items() if k == "reject"}
    return r


def select_rows(rows, cap):
    selected = {}
    for strict in (False, True):
        pool = [r for r in rows if r["job"][3] == strict and "reject" in r["slots"]]
        boards, seats, orders = Counter(), Counter(), Counter()
        picks = []
        for _ in range(min(cap, len(pool))):
            r = min(pool, key=lambda r: (boards[r["job"][0]], seats[r["job"][2]],
                                         orders[r["job"][1]], r["slots"]["reject"]["token"]))
            pool.remove(r)
            board, order, seat, _ = r["job"]
            boards[board] += 1
            orders[order] += 1
            seats[seat] += 1
            picks.append(dict(job=r["job"], group="reject", **r["slots"]["reject"]))
        selected[str(strict).lower()] = picks
    return selected


def label(r):
    s, m = core.replay(r)
    moves = [core.Action(k, core.freeze(args)) for k, args in m["moves"]]
    if moves[0] != core.Action("reject"):
        raise ValueError("Would modify an incumbent acceptance or counter")
    for move in moves:
        s.game.validate(move)
    keys = [int(core.stable("reject-only-premium-v1", r["job"], r["step"], i)[:15], 16)
            for i in range(core.TAPES)]
    memo = core.memory(s)
    return dict(row=r, menu=m, keys=keys,
                outcomes=[[core.branch(s, memo, a, key, m) for a in moves] for key in keys])


def choices(menu, models):
    m = models["terminal"]
    neutral = float((np.asarray(core.x(menu, 1)) / m["scale"]) @ m["coeff"])
    return dict(reject=0, neutral=1, premium=2, neutral_rank=int(neutral >= core.MARGIN),
                **{k: core.select(menu, v) for k, v in models.items()})


def measure(rows, models):
    totals = {}
    deltas = {}
    for r in rows:
        group = str(r["row"]["job"][3]).lower()
        a = choices(r["menu"], models)
        g = totals.setdefault(group, {k: Counter() for k in ARMS})
        d = deltas.setdefault(group, {})
        board = d.setdefault(r["row"]["job"][0], np.zeros(4, dtype=int))
        board[3] += len(r["outcomes"])
        for k, j in a.items():
            z = g[k]
            z["menus"] += 1
            z["premium_quotes"] += j == 2
            z["neutral_quotes"] += j == 1
            z["menus_exact_closed"] += any(t[j]["exact_trade"] for t in r["outcomes"])
            for tape in r["outcomes"]:
                z["wins"] += tape[j]["win"]
                z["net"] += tape[j]["net"]
                z["tapes"] += 1
                z["exact_trades"] += tape[j]["exact_trade"]
        for t in r["outcomes"]:
            v = t[a["card_value"]]["win"]
            for j, k in enumerate(("reject", "neutral_rank", "terminal")):
                board[j] += v - t[a[k]]["win"]
    ci = {}
    for group, boards in deltas.items():
        v = np.array(list(boards.values()))
        indices = np.random.default_rng(337).integers(0, len(v), size=(5000, len(v)))
        draws = v[indices].sum(axis=1)
        ci[group] = dict(boards=len(v),
                         pp_bounds=(100*np.quantile(draws[:,:3]/draws[:,3:4], [.025,.975], axis=0)).tolist())
    return totals, ci


def gate(totals, ci):
    if set(totals) != {"true", "false"}:
        return False
    g = totals["false"]
    target = g["card_value"]
    return (target["premium_quotes"] >= 8
            and all((target["wins"] - g[k]["wins"])/target["tapes"] >= .015
                    for k in ("reject", "neutral_rank", "terminal"))
            and min(ci["false"]["pp_bounds"][0]) > 0
            and ci["true"]["pp_bounds"][0][0] > -3)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--seed", type=int, default=BAND)
    a = p.parse_args()
    docs = Path("docs")
    cat = {r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    champ = (docs/cat[core.CONTROL]["path"]).read_bytes()
    graph = (docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest() != core.PIN:
        raise ValueError("Unexpected incumbent")
    jobs = schedule(a.seed)
    meta = dict(seed=a.seed, base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                champion=core.PIN, graph=sha256(graph).hexdigest(),
                simulator=sha256(Path("simulator.py").read_bytes()).hexdigest(),
                core=sha256(Path(core.__file__).read_bytes()).hexdigest(),
                source=sha256(Path(__file__).read_bytes()).hexdigest(),
                schedule=core.stable(jobs), tapes=core.TAPES, features=core.BASE)
    raw, plan, hashes, labels, models = {}, {}, {}, {}, {}
    with ProcessPoolExecutor(a.workers, initializer=core.init,
                             initargs=(str(docs/"runtime"), json.loads(champ), graph)) as pool:
        for k, part in jobs.items():
            raw[k] = []
            for i, r in enumerate(pool.map(census, part, chunksize=2),1):
                raw[k].append(r)
                if i % 72 == 0:
                    print(k,"census",i,len(part),flush=True)
            plan[k] = select_rows(raw[k], CAP[k])
        for k, v in (("census", raw), ("plan", plan)):
            hashes[k] = core.write_raw(a.output.with_suffix(f".{k}.json.gz"), v)
        counts = {k: {g:len(v) for g,v in p.items()} for k,p in plan.items()}
        enough = all(len(v) >= 24 and len({r["job"][0] for r in v}) >= 18
                     for groups in plan.values() for v in groups.values())
        print("frozen support",counts,enough,flush=True)
        if enough:
            for k in ("fit","hold"):
                rows = [v for g in plan[k].values() for v in g]
                labels[k] = []
                for i, r in enumerate(pool.map(label, rows),1):
                    labels[k].append(r)
                    if i % 16 == 0:
                        print(k,"labels",i,len(rows),flush=True)
                hashes[k] = core.write_raw(a.output.with_suffix(f".{k}.json.gz"), labels[k])
                if k == "fit":
                    models = {n:core.fit(labels[k],w) for n,w in (("terminal",0.),("card_value",.06))}
                    path = a.output.with_suffix(".model.json")
                    core.save(path,models)
                    hashes["model"] = sha256(path.read_bytes()).hexdigest()
                    print("model frozen",hashes["model"],flush=True)
    held, ci = measure(labels.get("hold",[]), models)
    report = dict(meta=meta, hashes=hashes, supported=enough, counts=counts, held=held, paired_ci=ci,
                  branches=3*core.TAPES*sum(map(len,labels.values())), diagnostic_pass=gate(held,ci))
    core.save(a.output,report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
