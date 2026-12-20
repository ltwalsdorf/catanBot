"""Validate the paired opening-road experiment without refitting."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path

import validate_first_port_road_large as lab


def audit(path):
    report=json.loads(path.read_bytes())
    assert report["status"]=="complete"
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_bytes())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (lab.CHAMP,"graph-imitation")]
    assert sha256(champ).hexdigest()==lab.PIN
    for k,b in dict(champion=champ,graph=graph,simulator=Path("simulator.py").read_bytes(),
        asp=Path("training/policies/planning_first_port_road.py").read_bytes(),
        evaluator=Path(lab.__file__).read_bytes()).items():
        assert report["pins"][k]==sha256(b).hexdigest()
    base=json.loads(champ)
    cfgs={"candidate":{**base,"architecture":lab.ARCH,"first_port_road":lab.CONFIG},"incumbent":base}
    assert report["candidate"]==cfgs["candidate"]
    assert report["boards"]==lab.BOARDS and report["starts"]==lab.START
    lab.init(str(docs/"runtime"),base,graph)
    seen=set()
    audits={}
    for name,start in lab.START.items():
        raw=path.with_suffix(f".{name}.json.gz").read_bytes()
        panel=report[name]
        assert sha256(raw).hexdigest()==panel["rows_sha256"]
        rows=json.loads(gzip.decompress(raw))
        seeds=[r["seed"] for r in rows]
        assert seeds==list(range(start,start+lab.BOARDS))
        assert seen.isdisjoint(seeds)
        seen.update(seeds)
        for r in rows:
            assert len(r["seats"])==4
            for p in r["seats"]:
                assert set(p)==set(cfgs)
                a,b=p["candidate"],p["incumbent"]
                assert a["first"]==b["first"]
                assert a["road"]==b["road"] or (a["distance"] in (1,2)
                           and (b["distance"] is None or a["distance"]<b["distance"]))
                for z in (a,b):
                    assert type(z["won"]) is bool
                    assert not z["first_side_port"] or z["paid_port"]
        expected=lab.summarize(rows,start)
        assert json.loads(json.dumps(expected))=={k:v for k,v in panel.items() if k!="rows_sha256"}
        for i in (0,lab.BOARDS-1):
            assert rows[i]==lab.compare(cfgs,start+i,i%6,name=="conservative")
        audits[name]=dict(boards=len(rows),games_per_policy=len(rows)*4,replayed_policy_games=16)
    return audits


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    lab.save(a.output,audit(a.input))
