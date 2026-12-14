"""Archive exact contested-site forks and matched tournament rows."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import argparse,gzip,json,re

OUTCOMES=("secured","rival_claim","vacant","focal_points","rival_points","won","rival_won","terminal_turn")

def metrics(rs):
    out=defaultdict(Counter)
    for r in rs:
        q=r["case"]
        if not q:continue
        t=out[f"{r['fold']}:{'strict' if r['strict'] else 'mixed'}:{q['anchor'][0]}"]
        t["cases"]+=1
        for j,(_,a,b) in enumerate(q["tapes"]):
            t.update({k:y-x for k,x,y in zip(OUTCOMES,a,b)})
            t[f"win_delta_tape_{j+1}"]+=b[5]-a[5]
    return {k:dict(v) for k,v in sorted(out.items())}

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
    raw=r.pop("source");r["causal_strata"]=metrics(raw)
    if a.native.is_file():
        r["native"]=json.loads(a.native.read_text());assert len(r["native"]["games"])==16
    else:
        assert r["decision"].startswith("reject: insufficient")
        r["native"]={"status":"not run: no fitted model"}
    t=a.tests.read_text();m=re.search(r"Ran (\d+) tests in ([\d.]+)s",t)
    assert m and re.search(r"^OK(?: \(skipped=\d+\))?$",t,re.M)
    r["tests"]=dict(tests=int(m[1]),seconds=float(m[2]),skipped=int(re.search(r"skipped=(\d+)",t)[1]) if "skipped=" in t else 0)
    r["scope"]=("Compare committing immediately to a legal contested settlement with the champion's actual road, bank, buy, or end action. "
                "The baseline continuation can still place that settlement later in the same turn; a change is a change of timing, not necessarily a new site choice. "
                "A rival contest needs an existing adjacent road and distance-rule legality; rival affordability is tracked from seat-visible public evidence. "
                "First-lap rival point and terminal rival win outcomes always refer to the same rival in both arms. A rival claim includes a blocking adjacent settlement. "
                "The fitted head sees no future dice tape; ordinary whole-game panels use the normal RNG.")
    r["row_schema"]={"source_tape":["tape_seed","incumbent_action","immediate_settlement"],
                     "source_outcome":OUTCOMES,"tournament_row":["seed","wins","seat_rotations","unfinished","extra_score_total"]}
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
