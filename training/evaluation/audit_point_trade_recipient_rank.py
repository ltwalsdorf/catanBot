"""Verify exact Ch371 sample, replay identity, paired labels and frozen fit."""
from hashlib import sha256
from pathlib import Path
import gzip
import json
import sys

from train_planning_v2 import save
import train_point_trade_recipient_rank as job


def read(path):
    blob = path.read_bytes()
    return sha256(blob).hexdigest(), json.loads(gzip.decompress(blob))


def audit(path):
    report = json.loads(path.read_bytes())
    pin, census = read(Path("experiments/challengers/371/paired.census.json.gz"))
    assert pin == report["source_census_sha256"] == job.PIN
    model = json.loads(path.with_suffix(".model.json").read_bytes())
    seen = set()
    total = 0
    for fold in ("fit","hold"):
        digest, rows = read(path.with_suffix(f".{fold}.json.gz"))
        assert digest == report["data_sha256"][fold]
        chosen = job.select(census[fold],fold)
        assert len(chosen) == len(rows)
        for (_,d,r),z in zip(chosen,rows,strict=True):
            assert all(z[k]==r[k] for k in ("seed","order","seat","strict"))
            assert d==z["direction"] and z["step"]==r["menus"][d]["step"]
            assert z["x"]==job.features(r["menus"][d],r["seat"])
            assert len(z["pairs"])==len(z["keys"])==report["tapes"][fold]
            for k,pair in zip(z["keys"],z["pairs"],strict=True):
                assert k not in seen
                seen.add(k)
                assert len(pair)==2
                for win,exact,amended,built,turn in pair:
                    assert all(v in (0,1) for v in (win,exact,amended,built))
                    assert exact+amended<=1 and turn>=r["menus"][d]["turn"]
                    total+=1
        if fold=="fit":
            assert job.fit(rows)==model
        assert job.serial(job.summarize(rows,model))==report["results"][fold]
    return dict(verified=True, continuations=total, independent_tapes=len(seen), paired=True,
                fit_reproduced_without_held=True)


if __name__=="__main__":
    p=Path(sys.argv[1])
    a=audit(p)
    save(p.with_name("audit.json"),a)
    print(a)
