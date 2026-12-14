"""Archive matched completed-opening strategy outcomes and tournament rows."""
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
    r["scope"]=("All three fixed strategy branches have identical actions and seat-visible state through the focal player first main decision at or after turn 16. "
                "Dispatch is frozen then; the profiles only change ordinary midgame choices, not setup, replies, or endgame proof paths. "
                "Features are visible production and topology, own current hand, and seat order, and recent public actions for the history head. Selection minimizes paired win loss relative to the incumbent and the current-state control. "
                "Held source results and independent tournament results use disjoint boards. Source uses ordinary dice and public observations.")
    r["row_schema"]={"source_outcome":["champion","expansion","development"],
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
