"""Compare a legal follow-up family shortlist to incumbent score-only nomination."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import gzip
import json
from pathlib import Path
from subprocess import check_output

from planning_certified_finish import initial, score, steps
from simulator import Action, COSTS, covers
from train_first_menu_prevalence_rank import KEYS, core, digest, locked, tapes
from train_graph_proposal_strata import setup
from train_planning_v2 import save
from train_project_menu_rank import pay
from train_recent_pooled_economic_rank import branch

SEEDS = {"discovery": 51947000, "replication": 51949000}
BOARDS = 60
SAMPLE = 8
TAPES = 4
PAID = {"city", "settlement", "road", "bank", "buy"}


def family_mask(v, root, a):
    node = pay(v, root, a)
    kinds = {m.kind for m in steps(node, v.seat, v.board)}
    if v.development_remaining > (a.kind == "buy") and covers(node.hand, COSTS["buy"]):
        kinds.add("buy")
    return kinds, score(node, v.seat)


def diverse(rows, natural, strongest):
    """Only propose something different with a unique, payable family."""
    n, s = natural[1], strongest[1]
    q = [x for x in rows if x[0] != strongest[0] and x[0].kind != strongest[0].kind
         and x[1] - (n | s)]
    return max(q, key=lambda x: (len(x[1] - (n | s)), x[2], x[3], x[0].kind, x[0].args), default=None)


def menu(bot, v, a, step, counts):
    if a.kind not in PAID or v.phase != "main" or v.offer is not None or not 3 <= v.scores[v.seat] <= 8:
        return
    kinds = {m.kind for m in v.actions if m.kind in PAID}
    if len(kinds) < 3:
        return
    counts["three_paid_families"] += 1
    scores = {m: bot.score(v, m) for m in v.actions if m.kind in PAID}
    if max(scores.values()) >= 100:
        return
    root = initial(v)
    options = []
    for m, value in scores.items():
        if m == a or (m.kind != a.kind and value >= scores[a] - 4):
            f, pts = family_mask(v, root, m)
            if pts >= 10:
                return
            options.append((m, f, pts, value))
    n = next(q for q in options if q[0] == a)
    rivals = [q for q in options if q[0] != a]
    if len({q[0].kind for q in rivals}) < 2:
        return
    counts["protected_credible"] += 1
    s = max(rivals, key=lambda q: (q[3], q[0].kind, q[0].args))
    b = diverse(rivals, n, s)
    if b is None:
        return
    counts["unique_payable_family"] += 1
    return dict(step=step, turn=v.turn, actions=[core.packed(q[0]) for q in (n,s,b)],
                families=[sorted(q[1]) for q in (n,s,b)], points=[q[2] for q in (n,s,b)],
                heuristic=[q[3] for q in (n,s,b)])


def trace(k, target=None):
    sim = core.source(*k)
    c = Counter()
    for i in range(20000):
        if sim.game.winner is not None:
            if target is not None:
                raise ValueError("Menu disappeared on replay")
            return {**dict(zip(KEYS, k, strict=True)), "position": None, "funnel": dict(c)}
        bot, v = sim.decision()
        prior = locked(bot)
        a = bot.choose(v)
        if v.seat == k[2] and sim.game.active == k[2] and not prior and not locked(bot):
            p = menu(bot,v,a,i,c)
            if p is not None:
                if target is not None:
                    assert p == target
                    return sim, v
                return {**dict(zip(KEYS, k, strict=True)), "position": p, "funnel": dict(c)}
        sim.advance(a)
    raise ValueError("Unfinished source")


def label(r):
    p = r["position"]
    s, v = trace(tuple(r[k] for k in KEYS), p)
    actions = [Action(k, tuple(args)) for k,args in p["actions"]]
    assert all(a in v.actions for a in actions)
    # Prefix dice generator cannot be deep-copied; each branch installs its own tape.
    s.game.__dict__.pop("dice", None)
    ts = tapes(r, TAPES)
    return {**r, "tapes": ts, "rollouts": [[branch(s,a,t,r["seat"]) for a in actions] for t in ts]}


def jobs(f):
    return [(SEEDS[f]+i,i%6,p,s) for i in range(BOARDS) for p in range(4) for s in (False,True)]


def select(rows):
    out = []
    for strict in (False, True):
        q = sorted((r for r in rows if r["strict"] == strict and r["position"]),
                   key=lambda r: sha256(f'{r["seed"]}/{r["seat"]}'.encode()).digest())
        used = set()
        for r in q:
            if r["seed"] not in used:
                used.add(r["seed"])
                out.append(r)
            if len(used) >= SAMPLE:
                break
    return out


def summary(rows, data):
    out = {}
    for strict in (False, True):
        r = [x for x in rows if x["strict"] == strict]
        d = [x for x in data if x["strict"] == strict]
        pairs = [t for x in d for t in x["rollouts"]]
        counts = Counter()
        for x in r:
            counts.update(x["funnel"])
        out[str(int(strict))] = dict(sources=len(r), counts=dict(counts),
            boards=len({x["seed"] for x in r if x["position"]}), menus=len(d), tapes=len(pairs),
            conditional_wins=[sum(t[j][0] for t in pairs) for j in range(3)])
    return out


def pins():
    i, h = setup()
    return i, {**h, "payable_family": digest(Path(__file__))}


def run(p, workers):
    i, h = pins()
    o = dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(), seeds=SEEDS, pins=h,
             files={}, folds={}, scope="coverage and conditional continuations, never full-game win rates")
    with ProcessPoolExecutor(workers, initializer=core.core.init, initargs=i) as pool:
        for f in SEEDS:
            rows = list(pool.map(trace,jobs(f),chunksize=2))
            o["files"][f+"_census"] = core.write_raw(p.with_suffix(f".{f}_census.gz"), rows)
            labels = list(pool.map(label,select(rows)))
            o["files"][f+"_labels"] = core.write_raw(p.with_suffix(f".{f}_labels.gz"), labels)
            o["folds"][f] = summary(rows,labels)
            save(p,o)
            print(f,o["folds"][f],flush=True)


def audit(p):
    o = json.loads(p.read_bytes())
    i,h = pins()
    assert o["seeds"] == SEEDS and o["pins"] == h and set(o["folds"]) == set(SEEDS)
    core.core.init(*i)
    def read(k):
        f = p.with_suffix(f".{k}.gz")
        assert digest(f) == o["files"][k]
        return json.loads(gzip.decompress(f.read_bytes()))
    seen, used, checks = set(), set(), 0
    for f in SEEDS:
        rows, data = read(f+"_census"), read(f+"_labels")
        keys = [tuple(x[k] for k in KEYS) for x in rows]
        assert keys == jobs(f) and not seen.intersection(k[0] for k in keys)
        seen.update(k[0] for k in keys)
        assert summary(rows,data) == o["folds"][f]
        for x,y in zip(select(rows),data,strict=True):
            assert {k:y[k] for k in x} == x and y["tapes"] == tapes(x,TAPES)
            assert not used.intersection(y["tapes"])
            used.update(y["tapes"])
            assert len(y["rollouts"]) == TAPES and all(len(z)==3 and all(a[0] in (0,1) for a in z)
                                                     for z in y["rollouts"])
        for s in (False,True):
            q = next((x for x in data if x["strict"]==s),None)
            if q:
                assert label({k:q[k] for k in (*KEYS,"position","funnel")}) == q
            else:
                r = max((r for r in rows if r["strict"]==s),key=lambda r:sum(r["funnel"].values()))
                assert trace(tuple(r[k] for k in KEYS)) == r
            checks += 1
    d = dict(passed=True, exact_replays=checks, branches=3*len(used), report_sha256=digest(p))
    save(p.with_suffix(".audit.json"),d)
    print(d)


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--audit", action="store_true")
    a = ap.parse_args()
    audit(a.output) if a.audit else run(a.output,a.workers)
