"""Archive Monopoly guard diagnostics and exact board evidence."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--prefix",type=Path,required=True)
    a=p.parse_args();d=a.run
    r=json.loads((d/"train.json").read_text())
    raw={k:{name:v.pop("rows") for name,v in r[k].items()} for k in ("pilot","audit")}
    for k in list(r):
        if k.endswith("_raw"):raw[k]=r.pop(k)
    for k in ("screen","conservative","mirror","strong"):
        if k in r and "results" in r[k]:r[k].pop("results")
    b=gzip.compress(json.dumps(raw,sort_keys=True,separators=(",",":")).encode(),mtime=0)
    r["raw_sha256"]=sha256(b).hexdigest()
    n=json.loads((d/"native.json").read_text())
    assert len(n["games"])>=12 and len({g["candidate"] for g in n["games"]})==4
    t=(d/"tests.log").read_text()
    assert "OK (skipped=1)" in t
    r["native"]=n
    r["tests"]=dict(run=int(re.search(r"Ran (\d+) tests",t)[1]),skipped=1)
    Path(str(a.prefix)+".json").write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
    Path(str(a.prefix)+".boards.json.gz").write_bytes(b)
if __name__=="__main__":main()
