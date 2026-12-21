"""Verify frozen prospective buy/wait shards and parity with archived decision probes."""
from argparse import ArgumentParser
from collections import Counter
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

import validate_buy_wait_once as lab

PRIOR=Path("experiments/challengers/469/paired.hold-labels.json.gz")


def stride_equivalence():
    raw=PRIOR.read_bytes()
    meta=json.loads(PRIOR.with_name("paired.json").read_bytes())
    assert sha256(raw).hexdigest()==meta["files"]["hold_labels"]
    count=0
    for z in json.loads(decompress(raw)):
        r=z["row"]
        target=r["position"]
        sim=lab.probe.core.source(*(r[k] for k in lab.probe.KEYS))
        for _ in range(20000):
            action,edit=lab.choice(sim,r["seat"],True)
            if edit is not None:
                assert edit["actions"]==target["actions"] and action.kind==target["actions"][1] and edit["turn"]==target["turn"]
                count+=1
                break
            sim.advance(action)
        else:
            raise AssertionError("Archived eligible prefix did not replay")
    return count


def audit():
    init,meta=lab.protocol()
    lab.probe.core.core.init(*init)
    claimed=json.loads((lab.ROOT/"status.json").read_bytes())
    assert claimed==json.loads(json.dumps(lab.status(meta)))
    disjoint=set()
    replays=0
    for i in map(int,claimed["completed_shards"]):
        rows,_=lab.verified(i)
        keys=[tuple(r[k] for k in ("style","seed","seat","order")) for r in rows]
        assert not disjoint.intersection(keys)
        disjoint.update(keys)
        assert set(Counter((style,order,seat) for style,_,seat,order in keys).values())=={7}
        for style in lab.START:
            pool=[r for r in rows if r["style"]==style]
            r=next((r for r in pool if r["candidate"]["edits"]),pool[0])
            assert r==lab.pair(tuple(r[k] for k in ("style","seed","seat","order")))
            replays+=2
    return dict(passed=True,probes=stride_equivalence(),replayed_policy_games=replays,
                complete=claimed["complete"],games_per_policy_per_lineup=claimed["completed_per_policy_per_lineup"],
                status_sha256=sha256((lab.ROOT/"status.json").read_bytes()).hexdigest())


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--output",required=True,type=Path)
    a=ap.parse_args()
    result=audit()
    lab.save(a.output,result)
    print(result)
