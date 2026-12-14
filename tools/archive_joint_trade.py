"""Write compact Challenger 157 report and raw game evidence."""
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
    a=p.parse_args()
    r=json.loads((a.run/"train.json").read_text())
    raw={}
    for k in ("pilot","audit"):
        raw[k]={j:row.pop("rows") for j,row in r[k].items()}
    for k in list(r):
        if k.endswith("_raw"):raw[k]=r.pop(k)
    for k in ("screen","conservative","mirror","strong"):
        if k in r and "results" in r[k]:r[k].pop("results")
    probe=json.loads((a.run/"probe.json").read_text())
    raw["interaction_probe"]=probe.pop("rows")
    r["interaction_probe"]=probe
    evidence=gzip.compress(json.dumps(raw,sort_keys=True,separators=(",",":")).encode(),mtime=0)
    r["raw_sha256"]=sha256(evidence).hexdigest()
    tests=(a.run/"tests.log").read_text()
    assert "OK (skipped=1)" in tests
    r["tests"]=dict(count=int(re.search(r"Ran (\d+) tests",tests)[1]),skipped=1)
    r["native_play"]=json.loads((a.run/"native.json").read_text())
    assert len(r["native_play"]["games"])>=12
    Path(str(a.prefix)+".boards.json.gz").write_bytes(evidence)
    Path(str(a.prefix)+".json").write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
