"""Verify disjoint panels, exact tables, and paired trade-funding rollouts."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path

import train_incoming_point_funding as lab
from train_planning_v2 import save


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def audit(p):
    report = json.loads(p.read_bytes())
    init,pins = lab.setup()
    pins["source"] = digest(Path(lab.__file__))
    assert pins == report["pins"]
    lab.core.core.init(*init)
    boards, tapes = set(), set()
    replays = branches = 0
    model = None
    for fold in ("fit","hold"):
        key = fold+"_census"
        if key not in report["files"]:
            assert fold == "hold" and not report["gate"] and model is None
            break
        cp = p.with_suffix(f".{fold}-census.json.gz")
        assert digest(cp) == report["files"][key]
        rows = json.loads(gzip.decompress(cp.read_bytes()))
        keys = [(lab.SEED+2000*(fold=="hold")+i,i%6,s,t) for i in range(lab.BOARDS)
                for s in range(4) for t in (False,True)]
        assert [tuple(r[k] for k in lab.KEYS) for r in rows] == keys
        b = {z[0] for z in keys}
        assert not b & boards
        boards.update(b)
        coverage, selected = lab.select(rows,fold)
        assert coverage == report["coverage"][fold]
        if not selected:
            assert not report["gate"] and fold+"_labels" not in report["files"]
            cells = set()
            for r in rows:
                signature = (r["strict"], tuple(sorted({q["stage"] for q in r["menus"].values()})))
                if signature not in cells:
                    assert lab.trace(tuple(r[k] for k in lab.KEYS)) == r
                    replays += 1
                    cells.add(signature)
            break
        lp = p.with_suffix(f".{fold}-labels.json.gz")
        assert digest(lp) == report["files"][fold+"_labels"]
        labeled = json.loads(gzip.decompress(lp.read_bytes()))
        assert len(labeled) == len(selected)
        cells = set()
        for q,r in zip(selected,labeled,strict=True):
            z = r["position"]
            assert {**r,"position":{k:v for k,v in z.items() if k not in ("tapes","runs")}} == q
            ts = lab.tapes(q,lab.TAPES[fold])
            assert z["tapes"] == ts and not tapes.intersection(ts)
            assert len(z["runs"]) == len(ts)
            for ar in z["runs"]:
                assert len(ar) == 2 and all(len(a)==6 and a[1]>=z["turn"] and
                    all(a[i] in (0,1) for i in (0,2,3,4,5)) for a in ar)
            branches += 2*len(ts)
            tapes.update(ts)
            cell = q["strict"],z["stage"]
            if cell not in cells:
                assert lab.label((q,lab.TAPES[fold])) == r
                cells.add(cell)
                replays += 1
        if fold == "fit":
            mp = p.with_suffix(".model.json")
            assert digest(mp) == report["files"]["model"]
            model = json.loads(mp.read_bytes())
            assert lab.fit(labeled) == model
        counts = lab.measure(labeled,model)
        assert counts == report[fold]
        assert all(c["matched_edits"] == c["recipe_edits"] for c in counts.values())
        if fold == "hold":
            assert report["gate"] == all(c["differing"] >= 2 and
                    c["recipe"] >= max(c[k] for k in ("natural","alternate","base","matched"))+2
                    for c in counts.values())
    return dict(passed=True, boards=len(boards), tapes=len(tapes), branches=branches,
                exact_replays=replays, report_sha256=digest(p))


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--input",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args = ap.parse_args()
    result = audit(args.input)
    save(args.output,result)
    print(result)
