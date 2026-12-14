"""Archive matched nonlinear midgame choice outcomes and tournament rows."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import argparse,gzip,json,re

def pack(path,value):
    raw=(json.dumps(value,sort_keys=True,separators=(",",":"))+"\n").encode()
    z=gzip.compress(raw,mtime=0);path.write_bytes(z)
    assert gzip.decompress(path.read_bytes())==raw
    return {"path":str(path),"sha256":sha256(z).hexdigest(),"bytes":len(z)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("output","result","native","tests"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();r=json.loads(a.result.read_text())
    assert r["decision"] and "audit" in r and not any(k.endswith("_partial") for k in r)
    raw=r.pop("source")
    if a.native.is_file():
        r["native"]=json.loads(a.native.read_text());assert len(r["native"]["games"])==16
    else:
        assert r["decision"].startswith("reject: insufficient")
        r["native"]={"status":"not run: no fitted model"}
    t=a.tests.read_text();m=re.search(r"Ran (\d+) tests in ([\d.]+)s",t)
    assert m and re.search(r"^OK(?: \(skipped=\d+\))?$",t,re.M)
    r["tests"]=dict(tests=int(m[1]),seconds=float(m[2]),skipped=int(re.search(r"skipped=(\d+)",t)[1]) if "skipped=" in t else 0)
    r["scope"]=("Fit a regularized nonlinear random-feature readout and a linear control to identical paired continuations. "
                "Each branch starts from the exact same simulation state and uses matched dice tapes only for causal labels; normal RNG applies in all whole-game evaluation panels. "
                "Inputs describe the public successor and the focal hand, preserve immediate score and incumbent certified wins, and do not expose actual opposing hands or the next development card. "
                "Stop after one action replacement per turn. Terminal wins dominate the label; first-lap public scoring provides weak shaping.")
    r["row_schema"]={"source_tape":["tape_seed","anchor_outcome","replacement_outcome"],
                     "source_outcome":["focal_won","first_lap_focal_points","terminal_focal_score","terminal_turn"],
                     "tournament_row":["seed","wins","seat_rotations","unfinished","extra_score_total"]}
    stem=a.output.stem
    for fold in ("fit","held"):
        z=[x for x in raw if x["fold"]==fold]
        h=pack(a.output.with_name(stem+"-source-"+fold+".json.gz"),z)
        r.setdefault("source_archives",{})[fold]={**h,"source_games":len(z)}
    boards={k.removesuffix("_raw"):r.pop(k) for k in list(r) if k.endswith("_raw")}
    for k,v in r["audit"].items():boards.setdefault("audits",{})[k]=v.pop("rows")
    r["boards_archive"]=pack(a.output.with_name(stem+"-boards.json.gz"),boards) if boards else {"status":"not run: sparse opportunity pilot"}
    a.output.write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
    print(r["decision"],r["tests"],r["boards_archive"],r["source_archives"])

if __name__=="__main__":main()
