"""Archive response-surface training results and compact exact board rows."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--prefix",type=Path,required=True)
    a=p.parse_args();d=a.run
    r=json.loads((d/"train.json").read_text())
    a1=json.loads((d/"audit.json").read_text())
    n=json.loads((d/"native.json").read_text())
    assert len(n["games"])==12
    assert len({g["candidate"] for g in n["games"]})==4
    tests=(d/"tests.log").read_text()
    assert "OK (skipped=1)" in tests
    data={k:r.pop(k) for k in list(r) if k.endswith("_raw")}
    for k in ("screen","conservative","mirror","strong"):
        if k in r and "results" in r[k]:r[k].pop("results")
    b=gzip.compress(json.dumps(data,separators=(",",":"),sort_keys=True).encode(),mtime=0)
    r.update(audit=a1,native=n,unittest_count=int(re.search(r"Ran (\d+) tests",tests)[1]),unittest_skips=1,
             exact_rows_sha256=sha256(b).hexdigest(),fit_game_count=sum(q[2] for k,m in data.items()
                 if k.startswith(("probe","select")) for rows in m.values() for q in rows))
    Path(str(a.prefix)+".boards.json.gz").write_bytes(b)
    Path(str(a.prefix)+".json").write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
