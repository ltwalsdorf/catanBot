"""Verify the archived game totals and calculate descriptive factorial contrasts."""
import argparse
import gzip
import json
from hashlib import sha256
from math import sqrt
from pathlib import Path
from statistics import mean, stdev


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    a=p.parse_args()
    report=json.loads(a.report.read_text())
    path=a.report.with_suffix(".boards.json.gz")
    assert sha256(path.read_bytes()).hexdigest()==report["raw_sha256"]
    with gzip.open(path,"rt") as f:
        rows=json.load(f)
    contrast={}
    for panel,arms in rows.items():
        seed,n,_=report["rules"]["panels"][panel]
        summary=report[panel].get("summary",report[panel])
        for name,row in arms.items():
            assert [r[0] for r in row]==list(range(seed,seed+n))
            assert all(r[2]==4 for r in row)
            assert sum(r[1] for r in row)==summary[name]["wins"]
            assert sum(r[3] for r in row)==summary[name]["unfinished"]
        if "develop-liquid" not in arms:
            continue
        e,l,d,m=[arms[k] for k in ("expand-repriced","expand-liquid",
                                   "develop-repriced","develop-liquid")]
        delta=[(a[1]-b[1]-c[1]+d[1])/4 for a,b,c,d in zip(e,l,d,m)]
        spread=1.96*stdev(delta)/sqrt(len(delta))
        contrast[panel]={"board_interaction":mean(delta),
                         "approx_95": [mean(delta)-spread,mean(delta)+spread]}
    print(json.dumps(contrast,sort_keys=True))

if __name__=="__main__":
    main()
