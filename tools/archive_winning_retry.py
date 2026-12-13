"""Keep exact board outcomes and certified retry audit results compact and reproducible."""
from argparse import ArgumentParser
from hashlib import sha256
import gzip
import json
from pathlib import Path

def main():
    p=ArgumentParser(description=__doc__)
    for n in ("input","audit","native","output"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args()
    report=json.loads(a.input.read_text())
    assert report.get("decision") and not report["smoke"]
    panels={}
    for key,val in report.items():
        if isinstance(val,dict) and "results" in val:
            raw=val.pop("results")
            extra=val.pop("board_counters",None)
            assert len({tuple(x[0] for x in rows) for rows in raw.values()})==1
            assert all(x[2]==4 and x[3]==0 for rows in raw.values() for x in rows)
            panels[key]={"results":raw}
            if extra is not None:
                assert all([x[0] for x in extra[k]]==[x[0] for x in raw[k]] for k in raw)
                panels[key]["board_counters"]=extra
    assert {"probe_mixed","probe_strict","probe_mirror","select_mixed","select_strict","select_mirror"}<=panels.keys()
    audit=json.loads(a.audit.read_text())
    a.output.mkdir(exist_ok=True)
    s=a.output/"challenger-130-winning-retry"
    raw=json.dumps(panels,sort_keys=True,separators=(",",":")).encode()
    path=s.with_suffix(".boards.json.gz")
    path.write_bytes(gzip.compress(raw,compresslevel=9,mtime=0))
    report["raw_data"]={"path":str(path),"bytes":path.stat().st_size,"sha256":sha256(path.read_bytes()).hexdigest(),
                        "raw_sha256":sha256(raw).hexdigest(),
                        "board_columns":["board_seed","wins","games","unfinished","focal_points_sum"]}
    report["audit"]=audit
    report["native"]=json.loads(a.native.read_text())
    s.with_suffix(".json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(report["raw_data"])

if __name__=="__main__":main()
