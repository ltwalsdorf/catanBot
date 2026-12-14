"""Archive exact same-partner branches and all completed tournament repetitions."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import gzip
import json
import re

OUTCOMES=("direct_closed","direct_exact","direct_net_cards","focal_first_lap_points",
          "same_rival_first_lap_points","later_first_lap_focal_deals","focal_won","same_rival_won","terminal_turn")

def metrics(rs):
    records=defaultdict(Counter)
    for r in rs:
        q=r["case"]
        if not q:continue
        kind="high" if sum(q["price"][0][2])>sum(q["anchor"][2]) else "low"
        key=f"{r['fold']}:{'strict' if r['strict'] else 'mixed'}:{kind}"
        counts=records[key]
        counts["cases"]+=1
        assert q["anchor"][:2]==q["price"][0][:2]
        for z,(seed,a,b,c) in enumerate(q["tapes"],1):
            for name,out in (("price",b),("skip",c)):
                for k,x,y in zip(OUTCOMES,a,out):
                    counts[f"{name}_{k}_delta"]+=y-x
                counts[f"{name}_wins_tape_{z}_delta"]+=out[6]-a[6]
    return {k:dict(v) for k,v in sorted(records.items())}

def pack(path,value):
    raw=(json.dumps(value,sort_keys=True,separators=(",",":"))+"\n").encode()
    z=gzip.compress(raw,mtime=0)
    path.write_bytes(z)
    assert gzip.decompress(path.read_bytes())==raw
    return {"path":str(path),"sha256":sha256(z).hexdigest(),"bytes":len(z)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("output","result","native","tests","parity"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args();r=json.loads(a.result.read_text())
    assert r["decision"] and r["audit"] and not any(k.endswith("_partial") for k in r)
    raw=r.pop("source");r["causal_strata"]=metrics(raw)
    r["native"]=json.loads(a.native.read_text());assert len(r["native"]["games"])==16
    r["parity"]=json.loads(a.parity.read_text());assert r["parity"]["games"]==16
    s=a.tests.read_text()
    test=re.search(r"Ran (\d+) tests in ([\d.]+)s",s)
    assert test and re.search(r"^OK(?: \(skipped=\d+\))?$",s,re.M)
    r["tests"]=dict(tests=int(test[1]),seconds=float(test[2]),skipped=int(re.search(r"skipped=(\d+)",s)[1]) if "skipped=" in s else 0)
    r["scope"]=("Same recipient and same card paid by the proposer in the price arms. One affordable posted request card is added or removed; actual affordability is estimated from seat-visible public tracking. "
                "The no-deal branch chooses an incumbent-ranked legal ordinary action and consumes the ordinary-offer budget for this turn. "
                "The direct label ends at the first rejection, cancellation or completed trade and includes confirmed counteroffers as non-exact. Later first-lap deals are measured separately. "
                "First-lap recipient effects refer to the same rival in all three branches. Source tapes are diagnostic, not used in any release panel. "
                "The terminal-only head and outcome-plus-economy head share the same exact cases, features and candidate menus. Training archive does not change the site.")
    r["row_schema"]={"source_tape":["tape_seed","incumbent_quote","alternate_price","no_deal"],
                     "source_outcome":OUTCOMES,
                     "tournament_row":["seed","wins","seat_rotations","unfinished","extra_score_total"]}
    stem=a.output.stem
    for fold in ("fit","held"):
        z=[x for x in raw if x["fold"]==fold]
        h=pack(a.output.with_name(stem+"-source-"+fold+".json.gz"),z)
        r.setdefault("source_archives",{})[fold]={**h,"source_games":len(z)}
    boards={k.removesuffix("_raw"):r.pop(k) for k in list(r) if k.endswith("_raw")}
    for k,v in r["audit"].items():boards.setdefault("audits",{})[k]=v.pop("rows")
    r["boards_archive"]=pack(a.output.with_name(stem+"-boards.json.gz"),boards)
    a.output.write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
    print(r["decision"],r["tests"],r["source_archives"],r["boards_archive"])

if __name__=="__main__":main()
