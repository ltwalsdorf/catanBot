"""Write deterministic, separated source and tournament artifacts for Challenger 173."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import gzip
import json
import re

def metrics(rs):
    ret={}
    for fold in ("fit","held"):
        counts=Counter();out=defaultdict(Counter)
        for r in (x for x in rs if x["fold"]==fold):
            counts["source_games"]+=1;counts["quote_menus"]+=r["exposures"]
            q=r["case"]
            if not q:continue
            strat=("strict" if r["strict"] else "mixed")+("-same-partner" if
                   q["anchor"][0][0]==q["other"][0][0] else "-different-partner")
            counts["sampled_cases"]+=1
            for z,(_t,a,b) in enumerate(q["tapes"]):
                m=out[strat];m["pairs"]+=1
                m[f"win_delta_tape_{z+1}"]+=b[7]-a[7]
                m["closed_delta"]+=b[0]-a[0]
                m["exact_delta"]+=b[1]-a[1]
                m["net_cards_delta"]+=b[2]-a[2]
                m["same_turn_build_delta"]+=b[3]-a[3]
                m["first_lap_point_delta"]+=b[5]-a[5]
                m["partner_first_lap_point_delta"]+=b[6]-a[6]
        ret[fold]=dict(counts=dict(counts),strata={k:dict(v) for k,v in out.items()})
    return ret

def pack(path,record):
    z=gzip.compress((json.dumps(record,sort_keys=True,separators=(",",":"))+"\n").encode(),mtime=0)
    path.write_bytes(z)
    assert json.loads(gzip.decompress(path.read_bytes()))==record
    return {"path":str(path),"sha256":sha256(z).hexdigest(),"bytes":len(z)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("output","result","native","tests","parity"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args();r=json.loads(a.result.read_text())
    assert r["decision"] and r["audit"] and not any(k.endswith("_partial") for k in r)
    raw=r.pop("source");r["causal_strata"]=metrics(raw)
    r["row_schema"] = {
        "source_pair": ["tape_seed", "anchor_outcome", "alternative_outcome"],
        "source_quote": ["arguments", "incumbent_prior", "public_features"],
        "source_features_prefix": ["bias", "recipient_net", "requested", "available_size",
            "affordability", "maker_score", "responder_score", "recipient_history_net",
            "recipient_history_support", "same_price_history", "same_price_support"],
        "source_outcome": ["confirmed_same_partner", "confirmed_exact", "focal_net_cards",
            "own_same_turn_point_builds", "own_same_turn_dev_buys", "own_first_lap_public_points",
            "quoted_recipient_first_lap_public_points", "focal_win", "quoted_recipient_win", "terminal_turn"],
        "tournament_row": ["seed", "wins", "seat_rotations", "unfinished", "extra_score_total"],
    }
    r["native"]=json.loads(a.native.read_text());assert len(r["native"]["games"])==16
    r["parity"]=json.loads(a.parity.read_text());assert r["parity"]["games"]==16
    s=a.tests.read_text()
    test=re.search(r"Ran (\d+) tests in ([\d.]+)s",s)
    assert test and re.search(r"^OK(?: \(skipped=\d+\))?$",s,re.M)
    r["tests"]=dict(tests=int(test[1]),seconds=float(test[2]),skipped=int(re.search(r"skipped=(\d+)",s)[1]) if "skipped=" in s else 0)
    r["scope"]=("Retain exact champion proof, response and confirmation paths. Train only ordinary quote ordering from public data and two matched continuation dice streams; use normal RNG in ordinary whole-game tests. "
                "The close-only control uses the same branches, features, and scale. Closed includes a confirmed counter with the same partner; exact requires the posted terms. "
                "Realized first-lap recipient progress is evaluated for each arm's quoted recipient, not a fixed rival if the recipient changes. This is a trade-specific reward, not a common-rival causal terminal outcome. "
                "This training archive does not alter the live application.")
    names=a.output.with_suffix("")
    for fold in ("fit","held"):
        z=[x for x in raw if x["fold"]==fold]
        h=pack(names.with_name(names.name+"-source-"+fold+".json.gz"),z)
        r.setdefault("source_archives",{})[fold]={**h,"source_games":len(z)}
    boards={k.removesuffix("_raw"):r.pop(k) for k in list(r) if k.endswith("_raw")}
    for name,v in r["audit"].items():
        boards.setdefault("audits",{})[name]=v.pop("rows")
    r["boards_archive"]=pack(names.with_name(names.name+"-boards.json.gz"),boards)
    a.output.write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
    print(r["decision"],r["tests"],r["source_archives"],r["boards_archive"])

if __name__=="__main__":main()
