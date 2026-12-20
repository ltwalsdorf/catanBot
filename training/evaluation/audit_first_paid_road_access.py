"""Audit first-paid-road census, chosen menus and exact matched branches."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path
import train_first_paid_road_access as job


def audit(path):
    raw=path.read_bytes()
    report=json.loads(raw)
    groups={}
    for key,digest in report["files"].items():
        b=path.with_suffix(f".{key}.json.gz").read_bytes()
        assert sha256(b).hexdigest()==digest
        groups[key]=json.loads(decompress(b))
    data,rows=groups["census"],groups["labels"]
    assert [tuple(r[k] for k in job.KEYS) for r in data]==job.jobs()
    assert job.selection(data)==[r["row"] for r in rows]
    assert report["diagnostic"]==job.metrics(rows,data)
    init,pins=job.framework.setup()
    assert report["pins"]==pins and report["job"]==sha256(Path(job.__file__).read_bytes()).hexdigest()
    job.core.core.init(*init)
    by_cell={}
    all_tapes=set()
    for r in rows:
        cell=(r["row"]["strict"],r["row"]["position"]["deficit"])
        by_cell.setdefault(cell,r)
        assert len(r["tapes"])==len(set(r["tapes"]))==len(r["outcomes"])==job.TAPES
        assert not all_tapes.intersection(r["tapes"])
        all_tapes.update(r["tapes"])
        a,b=r["row"]["position"]["safe"]
        assert len(b)>len(a)
        assert all(len(pair)==2 and all(q[0] in (0,1) and 0<=q[3]<=q[2]<=1 for q in pair)
                   for pair in r["outcomes"])
    for r in by_cell.values():
        assert job.label(r["row"])==r
    for strict in (False,True):
        skipped=next(r for r in data if r["strict"]==strict and not r["position"])
        assert job.census(tuple(skipped[k] for k in job.KEYS))==skipped
    return dict(passed=True,report_sha256=sha256(raw).hexdigest(),replayed_menu_cells=len(by_cell),
                tapes=len(all_tapes),sources=len(data))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=audit(a.report)
    job.save(a.output,result)
    print(result)
