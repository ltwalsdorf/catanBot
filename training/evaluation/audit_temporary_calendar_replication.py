"""Audit Ch412 scope, matched panel, paired statistics, and exact replays."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

import replicate_temporary_calendar as lab
from train_planning_v2 import save


def audit(path):
    report=json.loads(path.read_bytes())
    pins,args=lab.frozen_inputs()
    assert report["pins"]==pins and report["source_report"]==lab.SOURCE_PIN
    assert (report["seed"],report["boards"],report["min_gain"])==(lab.SEED,lab.BOARDS,lab.MIN_GAIN)
    assert report["arms"]==list(lab.ARMS) and not report["published"]
    data=path.with_suffix(".games.json.gz").read_bytes()
    assert sha256(data).hexdigest()==report["raw_sha256"]
    rows=json.loads(decompress(data))
    lab.validate(rows)
    assert report["games"]==2*len(rows)==lab.BOARDS*16
    stats=json.loads(json.dumps(lab.metrics(rows)))
    assert stats==report["metrics"] and lab.qualifies(stats)==report["replicated"]
    lab.frozen.initialize(*args)
    count=0
    for strict in (False,True):
        for changed in (False,True):
            for odd in (False,True):
                r=next(r for r in rows if r["strict"]==strict and
                       (r["traces"][0]!=r["traces"][1])==changed and
                       bool((r["seed"]-lab.SEED)//6%2)==odd)
                exact=lab.match(tuple(r[k] for k in lab.KEYS))
                assert json.loads(json.dumps(exact))==r
                count+=1
    return dict(boards=lab.BOARDS,paired_games=len(rows),exact_replays=count,
                original_board_disjoint=True,all_archive_metrics_reproduced=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    save(a.output,audit(a.input))
