"""Freeze the live policy and locate repeatable bottlenecks on fresh board seeds."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import gzip
import json
from pathlib import Path
from subprocess import check_output

from audit_premium_receipts import init
from board import INCIDENT, POINTS
from fit_dense_value import CONTROL, PIN
from run import Simulation
from simulator import COSTS, covers
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard

SEED = 24047000
BOARDS = 48
KINDS = ("settlement", "city")
CHECKS = (6, 10, 14)
END_STATES = ("funded", "one_bank", "one_card", "multiple_cards", "no_sites")


def sites(g, p):
    return (
        sum(g.site_open(v) and any(g.roads[e] == p for e in INCIDENT[v])
            for v in range(len(POINTS))) if g.buildings.count((p, 1)) < 5 else 0,
        g.buildings.count((p, 1)) if g.buildings.count((p, 2)) < 4 else 0,
    )


def end_state(g, v):
    """Classify present, legal production paths; not hypothetical future sites."""
    n = sites(g, v.seat)
    possible = [COSTS[k] for i, k in enumerate(KINDS) if n[i]]
    if not possible:
        return "no_sites"
    deficit = min(sum(max(0, b-a) for a, b in zip(v.hand, c)) for c in possible)
    if not deficit:
        assert any(a.kind in KINDS for a in v.actions)
        return "funded"
    for a in v.actions:
        if a.kind != "bank":
            continue
        give, take = a.args
        h = list(v.hand)
        h[give] -= g.rate(v.seat, give)
        h[take] += 1
        if any(covers(h, c) for c in possible):
            return "one_bank"
    return "one_card" if deficit == 1 else "multiple_cards"


def marks(g, p):
    return (g.score(p), max(g.score(r) for r in range(4) if r != p),
            g.buildings.count((p, 1))+2*g.buildings.count((p, 2)),
            g.score(p, True), *sites(g, p))


class Trace:
    def __init__(self):
        self.snapshots = {}
        self.ends = Counter()
        self.flow = Counter()
        self.ends8 = Counter()
        self.win_tag = None
        self.first = {}
        self.trade_net = Counter()

    def count(self, g, p, event, source):
        k, x = event.kind, event.data
        if k == "gain" and x[0] == p:
            self.flow["setup" if source.startswith("setup") else ("development" if source=="plenty" else "dice")] += sum(x[1])
        elif k == "discard" and x[0] == p:
            self.flow["discard"] -= x[1]
        elif k == "steal":
            self.flow["robber"] += int(x[0] == p)-int(x[1] == p)
        elif k == "bank_trade" and x[0] == p:
            self.flow["bank"] += sum(x[2])-sum(x[1])
        elif k == "trade":
            q = x[0]
            net = (int(q.maker == p)-int(q.target == p))*(sum(q.take)-sum(q.give))
            self.flow["trade"] += net
            if p in (q.maker, q.target):
                self.trade_net["deals"] += 1
                self.trade_net["premium"] += net > 0
        elif k == "build" and x[0] == p and any(x[3]):
            self.flow[x[1]] -= sum(x[3])
            self.first.setdefault(x[1], g.turn//4+1)
        elif k == "buy" and x[0] == p:
            self.flow["buy"] -= sum(COSTS["buy"])
            self.first.setdefault("buy", g.turn//4+1)

    def read_end(self, g, v, paid_point):
        p = v.seat
        tag = end_state(g, v)
        self.ends[tag] += 1
        if not paid_point:
            self.ends["no_build:"+tag] += 1
        if g.score(p, True) >= 8:
            self.ends8[tag] += 1
        lap = g.turn//4+1
        if lap in CHECKS:
            self.snapshots[str(lap)] = marks(g,p)


def run(job):
    i, p, strict = job
    seed = SEED+i
    sim = Simulation(seed, core.seats_for(core._INCUMBENT,seed,p,standard.ORDERS[i%6],strict),
                     resource_observers=True)
    g = sim.game
    tr = Trace()
    paid = set()
    draft = None
    for _ in range(20000):
        if g.winner is not None:
            break
        b, v = sim.decision()
        try:
            a = b.choose(v)
        except KeyError as exc:
            # Never choose a substitute move or change opponent identity.
            agent = getattr(b, "bot", b)
            if exc.args != (19,) or type(agent).__name__ != "PpoBot":
                raise
            return dict(seed=seed,seat=p,order=i%6,censored="graph_padded_index_19",
                        turn=g.turn,phase=g.phase,actor=v.seat)
        if v.seat == p and a.kind == "end":
            tr.read_end(g, v, g.turn in paid)
        start = len(g.events)
        sim.advance(a)
        # Monopoly emits its public resource but not amounts transferred.
        if a.kind == "monopoly":
            now = sum(g.players[p].cards)
            diff = now - sum(tr.flow.values())
            tr.flow["development"] += diff
        for e in g.events[start:]:
            tr.count(g, p, e, "plenty" if a.kind == "plenty" else v.phase)
            if e.kind == "build" and e.data[0] == p and e.data[1] in KINDS and any(e.data[3]):
                paid.add(g.turn)
        assert sum(tr.flow.values()) == sum(g.players[p].cards), (a, g.events[start:],tr.flow)
        if draft is None and g.phase == "roll":
            draft = marks(g,p)
        if g.winner is not None:
            tr.win_tag = a.kind
    else:
        raise RuntimeError("unfinished source game")
    return dict(seed=seed,seat=p,order=i%6,winner=g.winner,turn=g.turn,draft=draft,
                snapshots=tr.snapshots,last=marks(g,p),ends=tr.ends,late=tr.ends8,
                flow=tr.flow,first=tr.first,trades=tr.trade_net,win_action=tr.win_tag)


def outcome(r):
    if "censored" in r:return "censored"
    if r["winner"] == r["seat"]:return "won"
    rivals = dict(zip([s for s in range(4) if s!=r["seat"]],standard.ORDERS[r["order"]]))
    return "lost_to_"+rivals[r["winner"]]


def summary(rows):
    groups = {}
    for name in sorted({outcome(r) for r in rows}):
        part = [r for r in rows if outcome(r)==name]
        record = groups[name] = {"games":len(part),"boards":len({r["seed"] for r in part})}
        if name == "censored":continue
        for field in ("ends","late","flow","trades"):
            sums = Counter()
            for r in part:
                # Counter.update retains negative resource totals.
                sums.update(r[field])
            record[field] = dict(sums)
        record["winner_moves"] = dict(Counter(r["win_action"] for r in part))
        record["final_true"] = dict(Counter(r["last"][3] for r in part))
        record["snapshots"] = {}
        for lap in map(str,CHECKS):
            vals = [r["snapshots"][lap] for r in part if lap in r["snapshots"]]
            record["snapshots"][lap] = dict(n=len(vals),
                public_gap=dict(Counter(x[0]-x[1] for x in vals)),
                structures=dict(Counter(x[2] for x in vals)),
                no_connected_site=sum(x[4]==0 for x in vals))
        record["first_purchase_by_lap"] = {
            k: {str(lap):sum(r["first"].get(k,10000)<=lap for r in part) for lap in CHECKS}
            for k in ("road","settlement","city","buy")}
    return groups


def priorities(rows):
    ends = Counter()
    for r in rows:
        ends.update(r.get("ends", {}))
    cohorts = {}
    for name in ("won", "lost", "lost_to_incumbent"):
        selected = [r for r in rows if (outcome(r).startswith("lost")
                    if name == "lost" else outcome(r) == name)]
        vals = [r["snapshots"]["6"] for r in selected if "6" in r["snapshots"]]
        cohorts[name] = dict(games=len(selected),
            final_8_or_more=sum(r["last"][3]>=8 for r in selected),
            observed_own_end_6=len(vals),
            structure_vp_sum_end_6=sum(x[2] for x in vals),
            public_gap_sum_end_6=sum(x[0]-x[1] for x in vals),
            paid_city_by_6=sum(r["first"].get("city",10000)<=6 for r in selected),
            paid_settlement_by_6=sum(r["first"].get("settlement",10000)<=6 for r in selected))
    return dict(observed_turn_ends=sum(ends[x] for x in END_STATES),
                funded=ends["funded"],bank_then_point=ends["one_bank"],cohorts=cohorts)


FOLLOWUP = ("Deprioritize direct end-turn bank-for-point overrides in this matchup: zero legal "
            "opportunities in either full panel. More losses terminate before eight true points "
            "than at or above eight; investigate early main-turn city/settlement conversion on fresh "
            "boards with same-state counterfactuals and a matched control. Early gaps are retrospective "
            "and can reflect dice luck, not a proven policy defect.")


def main():
    p = ArgumentParser(description=__doc__)
    for n in ("pages","raw","output"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a = p.parse_args()
    model = a.pages/"models"/(CONTROL+".json")
    assert sha256(model.read_bytes()).hexdigest()==PIN
    cfg = json.loads(model.read_text())
    graph_id = {x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}["graph-imitation"]
    graph = (a.pages/graph_id["path"]).read_bytes()
    raw = {}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
                             initargs=(str(a.pages/"runtime"),cfg,graph)) as pool:
        for name,strict in (("ordinary",False),("conservative",True)):
            raw[name] = list(pool.map(run, [(i,s,strict) for i in range(BOARDS) for s in range(4)],chunksize=2))
            print(name,Counter(outcome(r) for r in raw[name]),flush=True)
    with a.raw.open("wb") as f:
        with gzip.GzipFile(fileobj=f,filename="",mtime=0,mode="wb") as z:
            z.write((json.dumps(raw,sort_keys=True,separators=(",",":"))+"\n").encode())
    paired = Counter()
    for a0,a1 in zip(raw["ordinary"],raw["conservative"],strict=True):
        assert (a0["seed"],a0["seat"],a0["order"])==(a1["seed"],a1["seat"],a1["order"])
        paired[outcome(a0)+"/"+outcome(a1)] += 1
    report=dict(experiment=221,diagnostic_only=True,seed=SEED,boards=BOARDS,
        revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",incumbent=CONTROL,incumbent_sha256=PIN,
        graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        design="One fixed live focal policy, all four seats and balanced rival orders. Ordinary and conservative rival versions share starting seeds, not subsequent dice realizations. Frozen whole-game diagnostic, no policy tuning or release decision. Main-end snapshots only; terminating laps are censored rather than imputed. Turn resource balance is exact by source and expense. Funded and one-bank classification accounts for current legal sites, pieces, bank stock and exact payments; no causal claim about end decisions or resource flows. Grouped retrospectively by opponent who won.",
        rivals=[CONTROL,"graph-imitation","planning"],paired=dict(paired),
        raw=dict(path=str(a.raw),sha256=sha256(a.raw.read_bytes()).hexdigest()),
        results={k:summary(rows) for k,rows in raw.items()},
        priorities={k:priorities(rows) for k,rows in raw.items()},followup=FOLLOWUP)
    save(a.output,report)

if __name__=="__main__":main()
