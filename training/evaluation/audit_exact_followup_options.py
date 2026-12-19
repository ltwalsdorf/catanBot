"""Audit exact follow-up features and replay matched terminal samples."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

import train_exact_followup_options as c


def audit(path):
    r=json.loads(path.read_bytes())
    raw=path.with_suffix(".games.json.gz").read_bytes()
    model=path.with_suffix(".models.json").read_bytes()
    assert sha256(raw).hexdigest()==r["raw_sha256"]
    assert sha256(model).hexdigest()==r["model_sha256"]
    assert sha256(Path(c.__file__).read_bytes()).hexdigest()==r["pins"]["job"]
    data=json.loads(decompress(raw))
    assert set(data)=={"fit","hold"}
    for name,offset,n in (("fit",0,c.FIT),("hold",2000,c.HOLD)):
        rows=data[name]
        assert len(rows)==n*8
        assert {tuple(z["job"]) for z in rows}=={(c.SEED+offset+i,i%6,s,b)
                  for i in range(n) for s in range(4) for b in (False,True)}
        for z in rows:
            if case:=z["case"]:
                a,b=case["options"]
                assert len(a)==len(b)==len(case["followup"])==10
                assert [y-x for x,y in zip(a,b,strict=True)]==case["followup"]
                assert all(not any(o) for o,m in zip((a,b),case["actions"],strict=True) if m[0]=="end")
                assert len(case["rollouts"])==c.TAPES
                assert all(len(q)==2 and all(w in (0,1) and t>=case["turn"] for w,t in q)
                           for q in case["rollouts"])
    m=json.loads(model)
    assert all(c.fit(data["fit"],k=="exact")==v for k,v in m.items())
    assert c.metrics(data["hold"],m)==r["held"]
    assert c.advances(r["held"])==r["passed"]
    docs=Path("docs")
    catalog={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/catalog[k]["path"]).read_bytes() for k in (c.CONTROL,"graph-imitation")]
    assert sha256(champ).hexdigest()==r["pins"]["champ"] and sha256(graph).hexdigest()==r["pins"]["graph"]
    c.init(str(docs/"runtime"),json.loads(champ),graph)
    for rows in data.values():
        viable=[z for z in rows if z["case"]]
        for z in (viable[0],viable[len(viable)//2],viable[-1]):
            assert json.loads(json.dumps(c.collect(tuple(z["job"]))))==z
    print("Frozen fits, disjoint coverage, exact option deltas and six matched replays verified.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    audit(p.parse_args().path)
