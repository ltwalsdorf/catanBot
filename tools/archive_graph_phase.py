"""Archive exact paired states, ordinary audit rows and qualification report."""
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
    b=json.loads((a.run/"branches.json").read_text())
    assert len(b)==960
    r["exact_result_rows"]=sum("outcomes" in x for x in b.values())
    r["distinct_terminal_continuations"]=2*sum(len({tuple(map(str,k)) for k in row["actions"]})
                                            for row in b.values() if "outcomes" in row)
    raw={"branches":b,"audit":{k:v.pop("rows") for k,v in r["audit"].items()}}
    for name in ("screen","conservative","mirror","strong"):
        if name in r:raw[name]=r[name].pop("results")
    payload=gzip.compress(json.dumps(raw,sort_keys=True,separators=(",",":")).encode(),mtime=0)
    r["results_sha256"]=sha256(payload).hexdigest()
    native=json.loads((a.run/"native.json").read_text())
    text=(a.run/"tests.log").read_text()
    assert "OK (skipped=1)" in text
    assert len(native["games"])>=12 and len({x["candidate"] for x in native["games"]})==4
    r["native_play"]=native
    r["unittest_count"]=int(re.search(r"Ran (\d+) tests",text)[1])
    r["unittest_skips"]=1
    Path(str(a.prefix)+".branches.json.gz").write_bytes(payload)
    Path(str(a.prefix)+".json").write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
