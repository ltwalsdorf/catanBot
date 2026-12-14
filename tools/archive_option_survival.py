"""Archive the complete paired whole-game option-survival comparison."""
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
    r["scope"]=("Pay each action exactly and recompute the public build options. Compare intact values against a stress mixture after a public static-board roll: one sampled card removal in expectation, and optionally loss of one entire resource type. "
                "Second-best recipe value measures flexibility and is not an assertion that both builds can be purchased. "
                "Scenario weights are stress tests rather than estimated frequencies. Future robber moves, trades and discards are not forecast by the stress model. "
                "Keep existing winning proofs, trades and immediate public points intact. Tune weights in full games, compare the same-weight intact control, and preserve the usual independent release gates.")
    r["row_schema"]={"tournament_row":["seed","wins","seat_rotations","unfinished","extra_score_total"],
                     "audit_successor":["intact","expected_one_stolen_card","worst_one_resource_loss","public_score"]}
    boards={k.removesuffix("_raw"):r.pop(k) for k in list(r) if k.endswith("_raw")}
    for mode,v in r["audit"].items():
        rr=v.pop("rows");boards.setdefault("audits",{})[mode]=rr
        by={}
        for arm in v["totals"]:
            c=Counter()
            for *_,x in rr:
                for _,old,new,s,t in x[arm]["changes"]:c[f"{old[0]}->{new[0]}"]+=1
            by[arm]=dict(c)
        v["changed_action_kinds"]=by
    raw=(json.dumps(boards,sort_keys=True,separators=(",",":"))+"\n").encode()
    z=gzip.compress(raw,mtime=0)
    name=a.output.with_name(a.output.stem+"-boards.json.gz");name.write_bytes(z)
    assert gzip.decompress(name.read_bytes())==raw
    r["boards_archive"]={"path":str(name),"sha256":sha256(z).hexdigest(),"bytes":len(z)}
    a.output.write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
    print(r["decision"],r["tests"],r["boards_archive"])

if __name__=="__main__":main()
