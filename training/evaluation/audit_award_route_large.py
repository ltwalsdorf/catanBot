"""Verify the frozen thousand-game replay and independently replay selected boards."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import validate_award_route_large as lab
from train_planning_v2 import save


def audit(path):
    result=json.loads(path.read_bytes())
    if result["status"]!="complete":
        raise ValueError("Incomplete large validation")
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_bytes())}
    base,graph=[(docs/cat[k]["path"]).read_bytes() for k in (lab.CHAMP,"graph-imitation")]
    assert sha256(base).hexdigest()==lab.PIN
    for k,b in dict(champion=base,graph=graph,actor=Path(lab.actor.__file__).read_bytes(),
                    simulator=Path("simulator.py").read_bytes(),
                    evaluator=Path(lab.__file__).read_bytes()).items():
        assert sha256(b).hexdigest()==result["sha"][k]
    base=json.loads(base)
    cfg={"candidate":{**base,"award_route":"nearest"},"incumbent":base}
    assert result["candidate"]==cfg["candidate"]
    lab.init(str(docs/"runtime"),base,graph)
    seen=set()
    audited={}
    for name,(seed,n) in (("pilot",lab.PILOT),("validation",lab.FRESH)):
        ids=list(range(seed,seed+n))
        assert seen.isdisjoint(ids)
        seen.update(ids)
        panel=result[name]
        assert set(panel["results"])==set(cfg)
        assert 0==sum(v["unfinished"] for v in panel["summary"].values())
        for who,c in cfg.items():
            rows=panel["results"][who]
            assert [line[0] for line in rows]==ids
            assert all(g==4 and 0<=w<=4 and u==0 and 0<=vp<=88 for _,w,g,u,vp in rows)
            for i in (0,n-1):
                assert lab.runner.play((who,c,seed+i,i%6,"strong"))[1]==rows[i]
        calculated=lab.runner.describe(panel["results"],seed,n)
        assert json.loads(json.dumps(calculated))==panel
        if name=="pilot":
            assert {k:v["wins"] for k,v in panel["summary"].items()}==lab.EXPECTED
        audited[name]={"boards":n,"games_per_policy":4*n,"board_replays":4}
    return audited


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    save(a.output,audit(a.input))
