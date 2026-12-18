"""Verify recorded same-price trade coverage and provenance."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

from simulator import COSTS, covers
from resource_tracker import change
from census_point_trade_recipient import summarize
from train_planning_v2 import save


def audit(path):
    report = json.loads(path.read_bytes())
    raw = path.with_suffix(".census.json.gz")
    assert sha256(raw.read_bytes()).hexdigest() == report["census_sha256"]
    assert report["outcome_labels"] == 0
    rows = json.loads(gzip.decompress(raw.read_bytes()))
    assert set(rows) == {"fit", "hold"}
    n = report["boards"]
    for fold, offset in (("fit", 0), ("hold", 2000)):
        base = report["seed"] + offset
        games = rows[fold]
        expected = {(base+i,i%6,j,s) for i in range(n) for j in range(4) for s in (False,True)}
        assert len(games) == len(expected)
        assert {(r["seed"],r["order"],r["seat"],r["strict"]) for r in games} == expected
        for r in games:
            for direction, q in r["menus"].items():
                j, a, b = r["seat"], q["anchor"], q["alternate"]
                assert len({j,a,b}) == 3
                assert 0 < sum(q["give"]) == sum(q["take"]) <= min(q["hand_sizes"][a],q["hand_sizes"][b])
                assert covers(q["hand"],q["give"]) and not any(x and y for x,y in zip(q["give"],q["take"]))
                assert max(q["scores"]) < 8 and max(q["scores"][i] for i in (j,a,b)) < 7
                delta = q["scores"][b]-q["scores"][a]
                assert delta and direction == q["direction"] == ("lower" if delta<0 else "higher")
                assert q["goals"] and all(
                    not covers(q["hand"],COSTS[k]) and covers(change(q["hand"],q["give"],q["take"]),COSTS[k])
                    for k in q["goals"])
                assert r["counts"]["eligible_"+direction] > 0
    summary = {fold:summarize(xs) for fold,xs in rows.items()}
    assert report["summary"] == summary
    assert report["supported"] == [d for d in ("lower","higher") if all(
        regime["boards"][d] >= report["floors"][fold] for fold in rows for regime in summary[fold].values())]
    return dict(verified=True, games=2*n*8, born_on_disjoint_boards=True,
                menus=sum(len(r["menus"]) for xs in rows.values() for r in xs), outcome_labels=0)


if __name__ == "__main__":
    p = Path(sys.argv[1])
    report = audit(p)
    save(p.with_name("audit.json"),report)
    print(report)
