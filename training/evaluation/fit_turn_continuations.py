"""Board-held comparison of ordered own-turn action transitions."""
from collections import Counter, defaultdict
from copy import deepcopy
from random import Random
from diagnose_dice_variance import dice
from planning_turn_continuations import ARCH, KINDS, HISTORY, STAGES, eligible, key, menu, stage
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard


def draw(job):
    seed, i, focal, strict = job
    cfg = {**core._INCUMBENT, "architecture": ARCH, "continuations": {"table": {}}}
    game = Simulation(seed, core.seats_for(cfg, seed, focal, standard.ORDERS[i % 6], strict),
                      resource_observers=True)
    g = game.game
    lower = (8, 20, 32, 44, 56, 68)[(i + focal) % 6]
    rng = Random(seed * 4 + focal)
    offset = rng.randrange(3)
    for _ in range(20000):
        if g.winner is not None:
            return [seed, i, focal, strict, None]
        b, v = game.decision()
        queued = bool(getattr(b, "cert_queue", ()))
        a = b.choose(v)
        if (v.seat == focal and v.turn >= lower
                and eligible(b, v, a, queued, b.continuation_recent)):
            opts = menu(b, v, a)
            if opts and offset:
                offset -= 1
            elif opts:
                memo = {}
                for q in game.bots:
                    m = getattr(getattr(q, "bot", q), "model", None)
                    if m is not None:
                        memo[id(m)] = m
                turn = v.turn
                points = g.score(focal, True)
                tapes = [((seed * 4 + focal) * 64) + 2 * j for j in range(2)]

                def play(move, tape):
                    s = deepcopy(game, dict(memo))
                    h = s.game
                    h.dice = dice(tape)
                    h.rng.seed(tape + 1)
                    assert move in h.legal_actions()
                    s.advance(move)
                    follow = []
                    soon = None
                    for _ in range(20000):
                        if soon is None and (h.turn >= turn + 8 or h.winner is not None):
                            soon = h.score(focal, True) - points
                        if h.winner is not None:
                            return [h.winner, h.score(focal, True),
                                max(h.score(q, True) for q in range(4) if q != focal), h.turn, soon, follow]
                        bot, w = s.decision()
                        next_move = bot.choose(w)
                        if h.turn == turn and w.seat == focal:
                            follow.append(next_move.kind)
                        s.advance(next_move)
                    raise RuntimeError("Unfinished continuation branch")

                return [seed, i, focal, strict, [turn, stage(v), b.continuation_recent,
                     v.scores, a.kind, a.args, [play(a, t) for t in tapes],
                     [[c.kind, c.args, gap, [play(c, t) for t in tapes]] for c, gap in opts]]]
        game.advance(a)
    raise RuntimeError("Unfinished source game")


def fit(pool, a, report, calibration):
    rows = {(x[0], x[2]): x for x in report.get("labels_raw", [])}
    jobs = [(s + i, i, p, strict) for s, n, strict in calibration.values()
            for i in range(n) for p in range(4) if (s + i, p) not in rows]
    total = sum(n * 4 for _, n, _ in calibration.values())
    for j, row in enumerate(pool.map(draw, jobs, chunksize=2), 1):
        rows[row[0], row[2]] = row
        if j % 48 == 0:
            report["labels_raw"] = list(rows.values())
            save(a.output, report)
            print("Continuation source games", len(rows), "/", total, flush=True)
    report["labels_raw"] = data = [rows[k] for k in sorted(rows)]

    cells = defaultdict(list)
    no_history = defaultdict(list)
    pairs = defaultdict(list)
    held = []
    support = Counter()
    totals = Counter()
    for seed, i, f, strict, r in data:
        if not r:
            totals["unsupported"] += 1
            continue
        totals["held" if i % 5 == 0 else "train"] += 1
        _, st, prev, _, anchor, _, base, options = r
        out = []
        for alt, _, gap, labels in options:
            k = key(st, prev, anchor, alt)
            win = [(w[0] == f) - (z[0] == f) for z, w in zip(base, labels)]
            margin = [(w[1] - w[2]) - (z[1] - z[2]) for z, w in zip(base, labels)]
            outcome = sum(x + .028 * y for x, y in zip(win, margin)) / 2
            totals["pair_tapes"] += 2
            totals["changed_winner"] += sum(z[0] != w[0] for z, w in zip(base, labels))
            support[k] += 1
            out.append((k, gap, win, margin))
            if i % 5:
                cells[st, prev, anchor, alt].append(outcome)
                no_history[st, anchor, alt].append(outcome)
                pairs[anchor, alt].append(outcome)
        if not i % 5:
            held.append((seed, f, strict, out))
    report["fit_counts"] = {**totals, "sources": len(data), "distinct_transitions": len(support),
                             "branch_games": sum(2 * (1 + len(r[-1])) for *_, r in data if r)}
    report["support"] = dict(sorted(support.items()))
    ranking = {}
    configs = {}

    def diagnostics(t):
        picked = []
        for seed, f, strict, options in held:
            if not options:
                continue
            k, gap, wins, margins = max(options, key=lambda o: (t.get(o[0], 0.), o[1]))
            if t.get(k, 0.) > 0:
                picked.append((seed, f, strict, wins, margins, k))
        n = len(picked)
        groups = len({x[0] for x in picked})
        splits = [sum(x[3][i] for x in picked) / max(n, 1) for i in range(2)]
        margin = sum(sum(x[4]) for x in picked) / max(2*n, 1)
        strict = [x for x in picked if x[2]]
        strict_win = sum(sum(x[3]) for x in strict) / max(2*len(strict), 1)
        win = sum(splits) / 2
        return {"activation": n, "boards": groups, "win_gain": win, "tapes": splits,
                "margin": margin, "strict_count": len(strict), "strict_win": strict_win,
                "keys": dict(Counter(x[5] for x in picked))}

    for prior in (6, 18, 36):
        for floor in (.025, .055, .095):
            for conditional in (True, False):
                table = {}
                for st in STAGES:
                    for prev in HISTORY:
                        for anchor in KINDS:
                            for alt in KINDS:
                                cs = cells[st, prev, anchor, alt]
                                hs = no_history[st, anchor, alt]
                                ps = pairs[anchor, alt]
                                if len(ps) < 9 or len(hs) < 5 or (conditional and len(cs) < 4):
                                    continue
                                # Non-overlapping coarse parents avoid counting target observations twice.
                                outside = sum(ps) - sum(hs)
                                broad = outside / (len(ps) - len(hs) + prior)
                                outside_history = sum(hs) - sum(cs)
                                if conditional:
                                    partial = (outside_history + prior * broad) / (len(hs) - len(cs) + prior)
                                    value = (sum(cs) + prior * partial) / (len(cs) + prior)
                                else:
                                    value = (sum(hs) + prior * broad) / (len(hs) + prior)
                                excess = round(value - floor, 6)
                                if excess > 0:
                                    table[key(st, prev, anchor, alt)] = min(excess, 1.5)
                name = f"{'history' if conditional else 'no-history'}:{prior}:{floor}"
                summary = diagnostics(table)
                summary["table_size"] = len(table)
                ranking[name] = summary
                ok = (conditional and len(table) <= 155 and summary["activation"] >= 24
                      and summary["boards"] >= 16 and summary["win_gain"] >= .04
                      and min(summary["tapes"]) > 0 and summary["margin"] >= 0
                      and (summary["strict_count"] < 8 or summary["strict_win"] >= -.05))
                if ok:
                    configs[name] = {"table": table}
    for n in list(configs):
        static = ranking[n.replace("history:", "no-history:", 1)]
        s = ranking[n]
        # Compare net gains per held opportunity, not only conditional accuracy.
        if s["activation"] * s["win_gain"] < static["activation"] * static["win_gain"] + 1:
            configs.pop(n)
    report["fit_diagnostics"] = ranking
    report["qualified_profiles"] = sorted(configs)
    save(a.output, report)
    print(report["fit_counts"], {k:(r["activation"],round(r["win_gain"],4)) for k,r in ranking.items()}, flush=True)
    return configs, ranking
