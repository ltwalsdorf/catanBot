"""Archive exact paired perturbations and held-out matchup results."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import gzip
import json
import re

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("output","result","native","tests"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();r=json.loads(a.result.read_text())
    assert r["decision"] and r["audit"] and not any(k.endswith("_partial") for k in r)
    r["native"]=json.loads(a.native.read_text());assert len(r["native"]["games"])==16
    t=a.tests.read_text();m=re.search(r"Ran (\d+) tests in ([\d.]+)s",t)
    assert m and re.search(r"^OK(?: \(skipped=\d+\))?$",t,re.M)
    r["tests"]=dict(tests=int(m[1]),seconds=float(m[2]),skipped=int(re.search(r"skipped=(\d+)",t)[1]) if "skipped=" in t else 0)
    r["scope"]=("Estimate four signed policy directions in ordinary mixed, conservative and mirror play using the same boards and rotated seats. "
                "Use stratum-specific paired board gradients with coordinate shrinkage to find a maximin-style update. Compare an ordinary weighted pooled update built from the same perturbations. "
                "Fit the update length on disjoint boards. Preserve the incumbent proof and winning trade logic. All terminal scores come from the normal simulator RNG with matched starting seeds; no forced dice tapes.")
    r["row_schema"]={"tournament_row":["seed","wins","seat_rotations","unfinished","extra_score_total"]}
    boards={k.removesuffix("_raw"):r.pop(k) for k in list(r) if k.endswith("_raw")}
    for mode,v in r["audit"].items():
        boards.setdefault("audits",{})[mode]=v.pop("rows")
    raw=(json.dumps(boards,sort_keys=True,separators=(",",":"))+"\n").encode()
    z=gzip.compress(raw,mtime=0)
    name=a.output.with_name(a.output.stem+"-boards.json.gz");name.write_bytes(z)
    assert gzip.decompress(name.read_bytes())==raw
    r["boards_archive"]={"path":str(name),"sha256":sha256(z).hexdigest(),"bytes":len(z)}
    a.output.write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
    print(r["decision"],r["tests"],r["boards_archive"])

if __name__=="__main__":main()
