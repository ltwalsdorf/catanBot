"""Archive action forks and independent audit with the lap-backup report."""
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
    a=p.parse_args()
    r=json.loads((a.run/"train.json").read_text())
    forks=json.loads((a.run/"branches.json").read_text())
    assert len(forks)==672
    r["accepted_forks"]=sum("results" in x for x in forks.values())
    r["terminal_continuations"]=r["accepted_forks"]*4
    r["resolved_before_backup"]=sum(branch[3] for x in forks.values() if "results" in x for obs in x["results"] for branch in obs[1:])
    data=dict(branches=forks,audit={k:x.pop("rows") for k,x in r["audit"].items()})
    for k in ("screen","conservative","mirror","strong"):
        if k in r:data[k]=r[k].pop("results")
    raw=gzip.compress(json.dumps(data,sort_keys=True,separators=(",",":")).encode(),mtime=0)
    r["raw_sha256"]=sha256(raw).hexdigest()
    testlog=(a.run/"tests.log").read_text()
    assert "OK (skipped=1)" in testlog
    r["tests"]=dict(run=int(re.search(r"Ran (\d+) tests",testlog)[1]),skipped=1)
    r["native"]=json.loads((a.run/"native.json").read_text())
    assert len(r["native"]["games"])>=12 and len({g["candidate"] for g in r["native"]["games"]})==4
    Path(str(a.prefix)+".branches.json.gz").write_bytes(raw)
    Path(str(a.prefix)+".json").write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
