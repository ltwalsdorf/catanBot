"""Find repeatable accept/reject and confirm/cancel opportunities under the live policy."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean, stdev
from subprocess import check_output

from diagnose_dice_variance import dice
from fit_dense_value import CONTROL, PIN
from run import Simulation
from simulator import Action
from survey_midgame_branches import snapshot
import train_discard_horizon as core
import validate_strong as standard

PANELS = dict(fit=(21547000, 60), held=(21549000, 60))
TAPES = (0x791F7F31, 0xC3127D07)
CELLS = tuple((stage, price) for stage in ("accept", "confirm")
              for price in ("premium_paid", "even", "premium_received"))


def opportunity(v, a):
    """Use the exact legal menu and the focal perspective, not the active seat."""
    o = v.offer
    if o is None or v.phase != "main" or max(v.scores) >= 8:
        return None
    if v.seat == o.target and Action("accept") in v.actions:
        stage, no, pay, get = "accept", "reject", o.take, o.give
    elif v.seat == o.maker and Action("confirm") in v.actions:
        stage, no, pay, get = "confirm", "cancel", o.give, o.take
    else:
        return None
    if a.kind not in (stage, no) or Action(no) not in v.actions:
        return None
    net = sum(get) - sum(pay)
    price = "premium_paid" if net < 0 else "premium_received" if net > 0 else "even"
    return stage, price, no


def replay(start, action, quote, tape, focal):
    s = snapshot(start)
    g = s.game
    g.dice = dice(tape)
    idx, turn = len(g.events), g.turn
    g.validate(action)
    s.advance(action)
    # Count exact immediate execution only. A later recycled quote is a new deal.
    if action.kind == "accept":
        b, v = s.decision()
        s.advance(b.choose(v))
    executed = any(e.kind == "trade" and e.data == (quote,) for e in g.events[idx:])
    near = None
    for _ in range(20000):
        if near is None and (g.turn >= turn + 8 or g.winner is not None):
            near = [
                sum(e.kind == "build" and e.data[:2] in ((focal, "city"), (focal, "settlement"))
                    for e in g.events[idx:]),
                g.score(focal, private=True),
            ]
        if g.winner is not None:
            return [int(g.winner == focal), executed, *near, g.turn]
        b, v = s.decision()
        s.advance(b.choose(v))
    raise RuntimeError("Unfinished fork")


def game(cfg, job):
    i, seed, focal = job
    # Rotate the strict flag independently of the six board orders, balancing seats.
    strict = bool((i // 6 + focal) % 2)
    s = Simulation(seed, core.seats_for(cfg, seed, focal, standard.ORDERS[i % 6], strict),
                   resource_observers=True)
    g = s.game
    rng = Random((seed * 4 + focal) ^ 0xD397BE)
    saved = None
    exposure = Counter()
    n = blocked = counters = 0
    for _ in range(20000):
        if g.winner is not None:
            break
        b, v = s.decision()
        queued = bool(getattr(b, "cert_queue", ()))
        a = b.choose(v)
        if v.seat == focal and v.offer is not None:
            if a.kind == "counter":
                counters += 1
            if (row := opportunity(v, a)) is not None:
                if queued or b.last_certificate or b.last_winning_quote:
                    blocked += 1
                else:
                    stage, price, no = row
                    exposure[stage + ":" + price + ":" + a.kind] += 1
                    n += 1
                    if rng.randrange(n) == 0:
                        saved = snapshot(s), v.offer, stage, price, no, a.kind, v.turn, list(v.scores)
        s.advance(a)
    else:
        raise RuntimeError("Unfinished source")
    result = dict(seed=seed, focal=focal, strict=strict, exposure=dict(exposure),
                  protected=blocked, baseline_counters=counters, source_won=g.winner == focal)
    if saved:
        start, quote, stage, price, no, policy, turn, scores = saved
        tapes = [(seed * 4 + focal) ^ salt for salt in TAPES]
        result["case"] = dict(stage=stage, price=price, policy=policy, turn=turn, scores=scores,
                              tapes=[[t, replay(start, Action(stage), quote, t, focal),
                                      replay(start, Action(no), quote, t, focal)] for t in tapes])
    return result


def effects(rows, stage, price):
    cases = [(g["seed"], c) for g in rows if (c := g.get("case")) and
             c["stage"] == stage and c["price"] == price]
    out = {}
    for baseline, forced in ((stage, "negative"), ("reject" if stage=="accept" else "cancel", "positive")):
        boards = defaultdict(list)
        tape_net = [0] * len(TAPES)
        counts = Counter()
        for board, c in cases:
            if c["policy"] != baseline:
                continue
            counts["cases"] += 1
            for j, (_, pos, neg) in enumerate(c["tapes"]):
                orig, new = (pos, neg) if forced == "negative" else (neg, pos)
                d = new[0] - orig[0]
                boards[board].append(d)
                tape_net[j] += d
                counts.update(base_wins=orig[0], forced_wins=new[0], base_closes=orig[1],
                              forced_closes=new[1], focal_8_turn_build_delta=new[2]-orig[2])
        values = [mean(t) for t in boards.values()]
        mu = mean(values) if values else 0.
        width = 1.96 * stdev(values) / len(values)**.5 if len(values)>1 else 1.
        out[forced] = dict(counts, boards=len(values), gain=mu, ci95=[mu-width, mu+width],
                           tape_net=tape_net)
    return out


def result(rows):
    out = {}
    for stage, price in CELLS:
        for side, z in effects(rows, stage, price).items():
            out[":".join((stage, price, side))] = z
    return out


def eligible(z):
    return z["boards"] >= 10 and z["gain"] >= .02 and min(z["tape_net"]) > 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pages", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=7)
    a = p.parse_args()
    read = (a.pages/"models"/(CONTROL+".json")).read_bytes()
    assert sha256(read).hexdigest() == PIN
    cfg = json.loads(read)
    cat = {m["id"]:m for m in json.loads((a.pages/"bots.json").read_bytes())}
    graph = (a.pages/cat["graph-imitation"]["path"]).read_bytes()
    rows = {}
    with ProcessPoolExecutor(a.workers, initializer=core.init,
                             initargs=(str(a.pages/"runtime"), cfg, graph)) as pool:
        for k, (start, n) in PANELS.items():
            jobs = [(i,start+i,f) for i in range(n) for f in range(4)]
            rows[k] = list(pool.map(partial(game,cfg),jobs,chunksize=2))
            print(k, len(rows[k]), sum("case" in r for r in rows[k]), flush=True)
    data = {k:result(x) for k,x in rows.items()}
    possible = [k for k,z in data["fit"].items() if eligible(z)]
    lead = max(possible,key=lambda k:data["fit"][k]["gain"]*data["fit"][k]["boards"],default=None)
    held = bool(lead and eligible(data["held"][lead]) and data["held"][lead]["ci95"][0] > 0)
    exposures = {}
    for panel, games in rows.items():
        exposures[panel] = {}
        for strict in (False, True):
            count = Counter()
            for g in games:
                if g["strict"]==strict:
                    count.update(g["exposure"])
                    count.update(games=1, baseline_counters=g["baseline_counters"], protected=g["protected"])
            exposures[panel]["strict" if strict else "mixed"] = dict(count)
    archive = a.output.with_suffix(".boards.json.gz")
    with archive.open("wb") as dst, gzip.GzipFile(fileobj=dst,mode="wb",filename="",mtime=0) as cooked:
        cooked.write(json.dumps(rows,sort_keys=True,separators=(",",":")).encode())
    rep = dict(experiment=196, objective=__doc__, incumbent=CONTROL, incumbent_config_sha256=PIN,
               graph_sha256=sha256(graph).hexdigest(), ruleset="classic-knight-preroll-v1",
               simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
               main=check_output(["git","rev-parse","HEAD"],text=True).strip(),
               docs_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
               opponents=[CONTROL,"graph-imitation","planning"], panels=PANELS, tape_salts=TAPES,
               design="Sample one legal unprotected exact decision per focal game, uniformly over eligible visits. Exclude proposed counters, all visible scores 8+, never assume acceptance executes. Force one atomic action in each branch then resume the champion. Pair two fresh independent IID dice tapes within each case; use board-cluster descriptive intervals, not a release test. Source trajectories and publication gates use normal simulator draws. Branch results estimate local alternatives, not whole-policy wins.",
               fit_gate="10 boards, +2 pp, positive net wins on both tapes",
               held_gate="Meet fit rule plus positive lower 95% board-cluster bound, on one fit-selected cell",
               fit_lead=lead, replicated=held,
               decision="probe only: candidate policy still untested" if held else "no replicated trade execution intervention",
               per_cell=data, exposures=exposures, raw_name=archive.name,
               gzip_sha256=sha256(archive.read_bytes()).hexdigest())
    a.output.write_text(json.dumps(rep,indent=2,sort_keys=True)+"\n")
    print(rep["decision"], lead, flush=True)


if __name__ == "__main__":
    main()
