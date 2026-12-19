"""Recompute Ch389 board coverage, features fit, and terminal metrics."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

from train_rival_site_claim import NAMES, TAPES, fit, metrics
from validate_strong import ORDERS


def audit(path):
    report = json.loads(path.read_text())
    source_sets, label_sets, inputs = {}, {}, {}
    for kind, expected in report["hashes"].items():
        raw = path.with_suffix(f".{kind}.json.gz").read_bytes()
        assert sha256(raw).hexdigest() == expected, kind
        inputs[kind] = json.loads(gzip.decompress(raw))
    def key(r):
        return tuple(r[k] for k in ("seed","order","seat","strict"))
    for split,offset in (("fit",0),("hold",2000)):
        all_rows = inputs[split+".census"]
        expected = {(report["seed"]+offset+i,i%6,s,b)
                    for i in range(report["boards"]) for s in range(4) for b in (False,True)}
        assert len(all_rows) == len(expected) and {key(r) for r in all_rows} == expected
        source_sets[split] = {r["seed"] for r in all_rows}
        groups = {(b,n):[r for r in all_rows if r["strict"]==b and r["position"] and
                         r["position"]["name"]==n] for b in (False,True) for n in NAMES}
        assert report["coverage"][split] == {f"{int(b)}:{n}":len(v) for (b,n),v in groups.items()}
        for r in all_rows:
            p = r["position"]
            if p is None:
                continue
            assert ORDERS[r["order"]][[s for s in range(4) if s!=r["seat"]].index(p["rival"])] == p["name"]
            assert p["alternative"] != p["anchor"] and p["threatened"]
        if split not in inputs:
            assert min(map(len,groups.values())) < 4 or "fit" not in inputs
            continue
        labels = inputs[split]
        assert [{k:r[k] for k in (*("seed","order","seat","strict"),"position")} for r in labels] == [
            r for group in groups.values() for r in group[:14]]
        label_sets[split] = [t for r in labels for t in r["keys"]]
        for r in labels:
            assert len(r["outcomes"]) == TAPES[split] == len(r["keys"])
            for pair in r["outcomes"]:
                assert len(pair) == 2 and pair[1][2]==0
                assert all(len(v)==4 and v[0]+v[1]<=1 and v[3]>=r["position"]["turn"] for v in pair)
    assert not source_sets["fit"] & source_sets["hold"]
    tapes = [t for ts in label_sets.values() for t in ts]
    assert len(tapes) == len(set(tapes))
    if "fit" in inputs:
        mpath = path.with_suffix(".model.json")
        assert sha256(mpath.read_bytes()).hexdigest() == report["model_sha256"]
        model = json.loads(mpath.read_text())
        assert {k:fit(inputs["fit"],k=="conditioned") for k in model} == model
        for split in label_sets:
            assert metrics(inputs[split],model) == report[split]
    print("Audit passed:", sum(map(len,source_sets.values())), "disjoint boards;", len(tapes)*2,
          "paired terminal branches")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
