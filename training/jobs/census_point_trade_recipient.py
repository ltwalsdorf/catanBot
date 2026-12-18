"""Outcome-free census of same-price directed trades that fund a new point build."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from simulator import Action, COSTS, covers
from planning_certified_finish import certificate
from planning_economy_beam import access
from resource_tracker import change
from train_expert_disagreement import locked
from train_paid_bank_once import p, c
from train_planning_v2 import save

FLOORS = {"fit": 16, "hold": 12}
SEED = 39047000


def funded(v, give, take):
    after = change(v.hand, give, take)
    kinds = []
    for k, available in (
        ("city", v.buildings.count((v.seat, 2)) < 4 and (v.seat, 1) in v.buildings),
        ("settlement", v.buildings.count((v.seat, 1)) < 5 and access(v.buildings, v.roads, v.seat)),
    ):
        if available and not covers(v.hand, COSTS[k]) and covers(after, COSTS[k]):
            kinds.append(k)
    return kinds


def menu(v, a):
    """Use public totals to reject impossible counterparties, not infer affordability."""
    if (v.phase != "main" or v.offer is not None or a.kind != "offer"
        or max(v.scores) >= 8 or v.scores[v.seat] >= 7):
        return None
    target, give, take = a.args
    if target is None or sum(give) != sum(take):
        return None
    if v.scores[target] >= 7 or v.hand_sizes[target] < sum(take):
        return None
    point = funded(v, give, take)
    if not point or certificate(v):
        return None
    options = [j for j in range(4) if j not in (v.seat, target)
               and v.scores[j] < 7 and v.scores[j] != v.scores[target]
               and v.hand_sizes[j] >= sum(take)]
    if not options:
        return None
    # Prefer a lower visible threat; ties favor most public cards then earliest relative seat.
    alt = min(options, key=lambda j: (v.scores[j], -v.hand_sizes[j], (j-v.seat)%4))
    return dict(turn=v.turn, goals=point, anchor=target, alternate=alt,
                give=give, take=take, hand=v.hand, hand_sizes=v.hand_sizes, scores=v.scores,
                direction="lower" if v.scores[alt]<v.scores[target] else "higher")


def scan(task):
    s = c.source(*task)
    seed, order, seat, strict = task
    counts = Counter()
    picks = {}
    for i in range(20000):
        if s.game.winner is not None:
            return dict(seed=seed, order=order, seat=seat, strict=strict, counts=counts, menus=picks)
        b, v = s.decision()
        was = locked(b)
        a = b.choose(v)
        if v.seat == seat and a.kind == "offer":
            counts["offers"] += 1
            target, give, take = a.args
            if target is None:
                counts["broadcast"] += 1
            elif sum(give) == sum(take):
                counts["equal_directed"] += 1
                if funded(v, give, take):
                    counts["equal_directed_funds_point"] += 1
            if not was and not locked(b):
                q = menu(v, a)
                if q:
                    alt = Action("offer", (q["alternate"], give, take))
                    s.game.validate(alt)
                    counts["eligible_" + q["direction"]] += 1
                    picks.setdefault(q["direction"], dict(q, step=i))
        s.advance(a)
    raise ValueError("Unfinished source game")


def summarize(rows):
    result = {}
    for strict in (False, True):
        games = [g for g in rows if g["strict"] == strict]
        totals = Counter()
        for g in games:
            totals.update(g["counts"])
        board_support = {d: len({g["seed"] for g in games if d in g["menus"]})
                         for d in ("lower", "higher")}
        result["strict" if strict else "ordinary"] = dict(games=len(games),
                                                         counts=totals, boards=board_support)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--boards", type=int, default=96)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    if args.boards < 12 or args.boards % 12:
        raise ValueError("Use balanced six-order blocks in both halves")
    d = Path("docs")
    cat = {r["id"]: r for r in json.loads((d/"bots.json").read_bytes())}
    champ, graph = [(d/cat[k]["path"]).read_bytes() for k in (p.prior.CONTROL, "graph-imitation")]
    if sha256(champ).hexdigest() != p.prior.PIN:
        raise ValueError("Incorrect incumbent")
    rows = {}
    with ProcessPoolExecutor(args.workers, initializer=p.prior.init,
                             initargs=(str(d/"runtime"), json.loads(champ), graph)) as pool:
        for fold, offset in (("fit", 0), ("hold", 2000)):
            jobs = ((SEED+offset+i, i%6, j, strict) for i in range(args.boards)
                    for j in range(4) for strict in (False, True))
            rows[fold] = []
            for r in pool.map(scan, jobs, chunksize=2):
                rows[fold].append(r)
                if len(rows[fold]) % 192 == 0:
                    print(fold, len(rows[fold]), flush=True)
    summary = {fold: summarize(xs) for fold,xs in rows.items()}
    supported = [d for d in ("lower", "higher") if all(
        regime["boards"][d] >= FLOORS[fold] for fold in rows for regime in summary[fold].values())]
    digest = c.write_raw(args.output.with_suffix(".census.json.gz"), rows)
    save(args.output, dict(seed=SEED, boards=args.boards, floors=FLOORS, summary=summary,
         supported=supported, outcome_labels=0, census_sha256=digest, champ_sha256=p.prior.PIN,
         graph_sha256=sha256(graph).hexdigest(), simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
         base=check_output(["git","rev-parse","HEAD"],text=True).strip()))
    print(summary, "supported:", supported, flush=True)


if __name__ == "__main__":
    main()
