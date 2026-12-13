"""Archive exact terminal outcomes for each legal continuation type."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random


def summarize(data, held):
    slots = defaultdict(Counter)
    histories = defaultdict(Counter)
    coverage = Counter()
    for seed, idx, focal, strict, row in data:
        if (idx % 5 == 0) != held:
            continue
        coverage["sources"] += 1
        if row is None:
            continue
        coverage["supported"] += 1
        turn, stage, prior, scores, kind, args, parent, opts = row
        assert len(parent) == 2 and len(opts) == len({r[0] for r in opts})
        assert turn >= 8 and len(scores) == 4 and 0 <= scores[focal] < 8
        for alt, altargs, _, alternatives in opts:
            assert alt != kind and len(alternatives) == 2
            for x, y in zip(parent, alternatives):
                assert 0 <= x[0] < 4 and 0 <= y[0] < 4
                z = {"pairs":1, "incumbent":int(x[0]==focal), "alternate":int(y[0]==focal),
                     "changed_winner":int(x[0]!=y[0]), "early_point_delta":y[4]-x[4]}
                slots[seed].update(z)
                histories[f"{prior}:{kind}:{alt}"].update(z)
    total = Counter()
    for a in slots.values():
        total.update(a)
    draws = []
    boards = tuple(slots.values())
    rand = Random(132197)
    if boards:
        for _ in range(6000):
            q = rand.choices(boards, k=len(boards))
            draws.append(sum(r["alternate"]-r["incumbent"] for r in q)/sum(r["pairs"] for r in q))
        draws.sort()
    return {"source_coverage":dict(coverage), "boards":len(boards), **total,
            "descriptive_cluster_range":[draws[150],draws[5849]] if draws else None,
            "most_sampled_ordered_transitions":sorted(histories.items(),key=lambda x:-x[1]["pairs"])[:24]}


def main():
    p = ArgumentParser(description=__doc__)
    for n in ("input","audit","native","output"):
        p.add_argument("--"+n,type=Path,required=True)
    a = p.parse_args()
    report = json.loads(a.input.read_text())
    assert report["decision"] and not report["smoke"]
    data = report.pop("labels_raw")
    assert len(data)==len({(r[0],r[2]) for r in data})==report["fit_counts"]["sources"]
    panels = {}
    for k in tuple(report):
        if k.endswith("_boards_raw"):
            panels[k[:-11]] = report.pop(k)
        if isinstance(report.get(k),dict) and "results" in report[k]:
            t = report[k].pop("results")
            assert panels.get(k,t)==t
            panels[k] = t
    desc = {("held" if b else "fit"):summarize(data,b) for b in (False,True)}
    assert sum(x["pairs"] for x in desc.values())==report["fit_counts"]["pair_tapes"]
    assert sum(x["changed_winner"] for x in desc.values())==report["fit_counts"]["changed_winner"]
    d = a.output / "challenger-132-turn-continuations"
    raw = json.dumps({"labels":data,"panels":panels},separators=(",",":"),sort_keys=True).encode()
    dest = d.with_suffix(".paired.json.gz")
    dest.write_bytes(gzip.compress(raw,mtime=0))
    report["data"] = {"path":str(dest),"sha256":sha256(dest.read_bytes()).hexdigest(),
        "raw_sha256":sha256(raw).hexdigest(),
        "source_columns":["board_seed","offset","focal","strict","observation_or_null"],
        "observation_columns":["turn","stage","previous_action","scores","reference_kind",
                                "reference_args","reference_branches","alternatives"],
        "alternative_columns":["kind","args","reference_score_gap","branches"],
        "branch_columns":["winner","focal_points","max_rival_points","terminal_turn",
                          "early_point_gain","subsequent_own_actions_this_turn"],
        "fit_dice":"Two uninterrupted seed-matched dice streams with independent seeded per-game random streams; draw, steals and subsequent other actions can diverge."}
    report["descriptive"] = desc
    report["audit"] = json.loads(a.audit.read_text())
    report["native"] = json.loads(a.native.read_text())
    d.with_suffix(".json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(report["data"], {k:{n:x for n,x in v.items() if not n.startswith("most")} for k,v in desc.items()})

if __name__=="__main__":
    main()
