"""Emit deterministic, compact Ch216 summary and raw reproducibility archive."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

def endpoint(rows,k):
    result={target:Counter() for target in ("any_coleader","clockwise","other_coleaders","own")}
    for r in rows:
        for pair in r.get("tapes",[]):
            for target,seats in (("any_coleader",r["leaders"]),("clockwise",r["leaders"][:1]),
                ("other_coleaders",r["leaders"][1:]),("own",(r["seat"],))):
                for group in ((seat,) for seat in seats) if target=="other_coleaders" else (seats,):
                    values=[[b[k][p] for p in group] for b in pair]
                    t=result[target]
                    t["opportunities"]+=1
                    if any(None in z for z in values):t["censored"]+=1;continue
                    u,v=(int(any(z)) for z in values)
                    t["paired"]+=1;t["anchor"]+=u;t["alternative"]+=v
                    t["up"]+=v>u;t["down"]+=v<u
    return {k:dict(v) for k,v in result.items()}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("input","summary","raw","tests"):p.add_argument("--"+x,type=Path,required=True)
    a=p.parse_args()
    r=json.loads(a.input.read_text())
    assert r["decision"] and "Ran 803 tests" in a.tests.read_text() and "OK (skipped=1)" in a.tests.read_text()
    data=r.pop("positions")
    with a.raw.open("wb") as f:
        with gzip.GzipFile(fileobj=f,filename="",mtime=0,mode="wb") as z:
            z.write((json.dumps({"positions":data},sort_keys=True,separators=(",",":"))+"\n").encode())
    r.update(raw_data={"path":str(a.raw),"sha256":sha256(a.raw.read_bytes()).hexdigest()},
        design="Against the pinned strong lineup in four rotations, sample the first eligible robber action within each seeded seat-game with at least two rivals tied for top rival score (5+). Randomly choose a same-victim tile within 2.4 incumbent score units, then fork three paired independent dice tapes. Compare public-book, static resource-funding changes from clockwise single leader versus pooled co-leaders. Fit nonnegative slopes on disjoint fresh fit sets; held cases are compared by board, against each other and zero delta. Preserve all legal actions, win checks and hidden information boundaries.",
        board_coverage={n:len({r["seed"] for r in rows if "tapes" in r}) for n,rows in data.items()},
        endpoint_counts={n:{k:endpoint(rows,k) for k in ("ready","paid")} for n,rows in data.items()},
        limitations="Not a game-strength evaluation: the candidate tile is sampled, not a deployed policy. Static forecast ignores future reallocations except the immediate random theft, freezes stock and robber, uses elapsed seat distance rather than accounting for an extra current turn roll after a pre-roll Knight, and treats individual co-leader readiness as independent when pooling. Reject partial co-leader tape labels; separately count early endings.",
        replay="OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python audit_robber_coleaders.py --pages docs --output /tmp/ch216-check.json --workers 7",
        tests={"discovered":803,"skipped":1,"result":"passed","command":"python -m unittest discover"},
        native_play="Not applicable: this is a diagnostic, with no browser policy or runtime change.")
    a.summary.write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
    print(r["coverage"],r["board_coverage"],r["evaluation"],r["raw_data"])

if __name__=="__main__":main()
