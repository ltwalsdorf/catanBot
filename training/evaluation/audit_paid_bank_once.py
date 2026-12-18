"""Verify the frozen-rule replication, board coverage, and paired reporting."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json

import train_paid_bank_once as t
from train_planning_v2 import save


def audit(path):
    r=json.loads(path.read_bytes())
    m=r["meta"]
    for mod,k in ((t,"source_sha256"),(t.frozen,"rule_sha256")):
        if sha256(Path(mod.__file__).read_bytes()).hexdigest()!=m[k]:
            raise ValueError("Unexpected source")
    rows=t.p.prior.read(path.with_suffix(".games.json.gz"),r["games_sha256"],True)
    want=Counter((m["seed"]+i,i%6,j,s) for i in range(m["boards"]) for j in range(4) for s in (False,True))
    if Counter(tuple(x[k] for k in ("seed","order","seat","strict")) for x in rows)!=want:
        raise ValueError("Missing board, seat, order or regime")
    changes=Counter()
    for x in rows:
        a,b=x["outcomes"]
        if any(w not in (0,1) or e<0 for w,e in (a,b)):
            raise ValueError("Unexpected terminal value")
        if x["step"] is None:
            if a!=b or x["direction"] is not None or "actions" in x:
                raise ValueError("Changed a game with no eligible decision")
        else:
            k,h=[k for k,_ in x["actions"]]
            if k==h or {k,h} not in ({"bank","road"},{"bank","buy"}) or x["direction"]!=f"{k}>{h}":
                raise ValueError("Unexpected substitution")
            changes[str(x["strict"])]+=1
    scored=t.stats(rows,m["seed"])
    if json.loads(json.dumps(scored))!=r["results"] or t.passes(scored)!=r["diagnostic_pass"]:
        raise ValueError("Wrong paired summary")
    return dict(board_count=m["boards"],paired_games=len(rows),changes=changes)


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("report",type=Path)
    a.add_argument("output",type=Path)
    a=a.parse_args()
    save(a.output,audit(a.report))
