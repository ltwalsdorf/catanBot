"""Test an opponent-conditioned override for contested settlement placement."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from board import NEIGHBORS
from planning_settlement_race import accessible_rivals
from simulator import Action
from train_competing_project_rank import dice, memory, prior, sampled_future, source, write_raw
from train_expert_disagreement import locked
from train_planning_v2 import save
from validate_strong import ORDERS
import numpy as np

SEED = 40847000
NAMES = ("incumbent", "graph", "frozen")
TAPES = {"fit": 5, "hold": 8}


def capture(bot, v, a, row, step):
    if v.phase != "main" or a.kind != "settlement" or max(v.scores) >= 9:
        return None
    if accessible_rivals(v, a.args[0]) or bot.score(v, a) >= 100:
        return None
    alts = []
    for b in v.actions:
        if b.kind != "settlement" or b == a or a.args[0] in NEIGHBORS[b.args[0]]:
            continue
        rivals = accessible_rivals(v, b.args[0])
        if len(rivals) != 1:
            continue
        rival = next(iter(rivals))
        if v.hand_sizes[rival] < 3:
            continue
        gap = bot.score(v, a) - bot.score(v, b)
        if 0 <= gap <= 7:
            alts.append((gap, b.args[0], rival, rivals[rival]))
    if not alts:
        return None
    gap, site, rival, threatened = min(alts)
    # Strict adapters change negotiation, not the assigned rival identity.
    names = dict(zip((s for s in range(4) if s != v.seat), ORDERS[row["order"]]))
    return dict(step=step, turn=v.turn, anchor=a.args[0], alternative=site,
                rival=rival, name=names[rival], threatened=sorted(threatened),
                gap=gap, cards=v.hand_sizes[rival], distance=(rival-v.seat)%4,
                rival_points=v.scores[rival])


def trace(row, expected=None):
    s = source(*(row[k] for k in ("seed", "order", "seat", "strict")))
    for step in range(20000):
        if s.game.winner is not None:
            if expected is not None:
                break
            return None, s
        bot, v = s.decision()
        was_locked = locked(bot)
        a = bot.choose(v)
        if v.seat == row["seat"] and not was_locked and not locked(bot):
            p = capture(bot, v, a, row, step)
            if p is not None:
                if expected is not None and p != expected:
                    raise ValueError("Replay mismatch")
                return p, s
        s.advance(a)
    raise ValueError("Unfinished trajectory or missing position")


def collect(keys):
    row = dict(zip(("seed", "order", "seat", "strict"), keys, strict=True))
    p, _ = trace(row)
    return {**row, "position": p}


def branch(sim, site, key, seat, p):
    s = deepcopy(sim, memory(sim))
    g = s.game
    g.dice = dice(key ^ 0x64D63)
    sampled_future(g, key ^ 0x28DA1)
    a = Action("settlement", (site,))
    g.validate(a)
    s.advance(a)
    rival_claim = False
    start = g.turn
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner == seat), int(g.winner == p["rival"]), int(rival_claim), g.turn]
        bot, v = s.decision()
        a = bot.choose(v)
        if (v.turn < start + 4 and v.seat == p["rival"] and
                a.kind == "settlement" and a.args[0] in p["threatened"]):
            rival_claim = True
        s.advance(a)
    raise ValueError("Unfinished terminal continuation")


def label(args):
    row, n = args
    p, s = trace(row, row["position"])
    first = ((row["seed"] * 8 + row["seat"] * 2 + row["strict"]) * 20000 + p["step"]) * 16
    keys = list(range(first, first + n))
    return {**row, "keys": keys, "outcomes": [
        [branch(s, p[k], key, row["seat"], p) for k in ("anchor", "alternative")]
        for key in keys]}


def features(p, conditioned):
    x = [1, p["gap"]/7, min(p["cards"], 12)/12, p["distance"]/3, p["rival_points"]/10]
    if conditioned:
        x += [float(p["name"] == name) for name in NAMES]
    return x


def fit(rows, conditioned):
    x = np.asarray([features(r["position"], conditioned) for r in rows])
    y = np.asarray([np.mean([b[0]-a[0] for a,b in r["outcomes"]]) for r in rows])
    return np.linalg.solve(x.T@x + 4*np.eye(x.shape[1]), x.T@y).tolist()


def metrics(rows, models):
    out = {}
    for strict in (False, True):
        for name in (*NAMES, "all"):
            block = [r for r in rows if r["strict"] == strict and
                     (name == "all" or r["position"]["name"] == name)]
            c = Counter(menus=len(block))
            for r in block:
                p = r["position"]
                # Controls share the same eligible menu and margin.
                picks = {"anchor": 0, "always": 1}
                for k, m in models.items():
                    picks[k] = int(np.dot(features(p,k=="conditioned"),m) >= .035)
                c["conditioned_edits"] += picks["conditioned"]
                c["disagree"] += picks["conditioned"] != picks["pooled"]
                for pair in r["outcomes"]:
                    c["games"] += 1
                    c["rival_claim"] += pair[0][2]
                    c["rival_claim_alternative"] += pair[1][2]
                    for k,j in picks.items():
                        c[k] += pair[j][0]
                        c[k+"_rival_wins"] += pair[j][1]
            out[f"{int(strict)}:{name}"] = dict(c)
    return out


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--boards", type=int, default=120)
    p.add_argument("--workers", type=int, default=7)
    a = p.parse_args()
    if a.boards <= 0 or a.boards > 600 or a.boards % 6:
        p.error("Use complete order blocks")
    docs = Path("docs")
    cat = {k["id"]:k for k in json.loads((docs/"bots.json").read_text())}
    champ, graph = [(docs/cat[k]["path"]).read_bytes() for k in (prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest() != prior.PIN:
        raise ValueError("Wrong champion")
    report = dict(seed=a.seed, boards=a.boards, hashes={}, coverage={}, passed=False,
                  base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  pins={k:sha256(z).hexdigest() for k,z in dict(champion=champ,graph=graph,
                  simulator=Path("simulator.py").read_bytes(),job=Path(__file__).read_bytes()).items()})
    def raw(k, rows):
        report["hashes"][k] = write_raw(a.output.with_suffix(f".{k}.json.gz"), rows)
    model = None
    with ProcessPoolExecutor(a.workers, initializer=prior.base.init,
                             initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for split, offset in (("fit",0),("hold",2000)):
            jobs = [(a.seed+offset+i,i%6,s,b) for i in range(a.boards) for s in range(4) for b in (False,True)]
            rows = list(pool.map(collect,jobs,chunksize=4))
            raw(split+".census", rows)
            groups = {(b,n):[r for r in rows if r["strict"]==b and r["position"] and
                      r["position"]["name"]==n] for b in (False,True) for n in NAMES}
            report["coverage"][split] = {f"{int(b)}:{n}":len(v) for (b,n),v in groups.items()}
            print(split,report["coverage"][split],flush=True)
            if min(map(len,groups.values())) < 4 or (split=="hold" and model is None):
                continue
            selected = [r for v in groups.values() for r in v[:14]]
            outcomes = list(pool.map(label,((r,TAPES[split]) for r in selected)))
            raw(split,outcomes)
            if split == "fit":
                model = {k:fit(outcomes,k=="conditioned") for k in ("pooled","conditioned")}
                model_path = a.output.with_suffix(".model.json")
                save(model_path,model)
                report["model_sha256"] = sha256(model_path.read_bytes()).hexdigest()
            report[split] = metrics(outcomes,model)
            if split == "hold":
                report["passed"] = all(g["disagree"] >= 4 and
                    g["conditioned"] > max(g[k] for k in ("anchor","pooled","always"))
                    for key,g in report["hold"].items() if key.endswith(":all"))
    save(a.output,report)
    print(report.get("hold",{}),report["passed"],flush=True)


if __name__ == "__main__":
    main()
