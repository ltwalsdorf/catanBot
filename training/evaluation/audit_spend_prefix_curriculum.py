"""Check a frozen outcome curriculum and replay six actual paired records."""
from argparse import ArgumentParser
from gzip import decompress
from pathlib import Path
import json
from hashlib import sha256

import train_spend_prefix_curriculum as c


def audit(path):
    r=json.loads(path.read_bytes())
    raw=path.with_suffix(".games.json.gz").read_bytes()
    weights=path.with_suffix(".models.json").read_bytes()
    assert sha256(raw).hexdigest()==r["raw_sha256"]
    assert sha256(weights).hexdigest()==r["models_sha256"]
    assert sha256(Path(c.__file__).read_bytes()).hexdigest()==r["pins"]["job"]
    data=json.loads(decompress(raw))
    assert set(data)=={"anchor","explore","hold"}
    for k,rows in data.items():
        tested=k=="hold"
        n,lo=(c.HOLD,c.SEED+2000) if tested else (c.FIT,c.SEED)
        assert len(rows)==n*8
        assert {tuple(z["job"][:4]) for z in rows}=={
            (lo+i,i%6,s,b) for i in range(n) for s in range(4) for b in (False,True)}
        for z in rows:
            assert (z["job"][4]!=0)==(k=="explore")
            if case:=z["case"]:
                assert len(case["x"])==23 and 24<=case["turn"]<56
                assert any(m[0]!=case["actions"][0][0] for m in case["actions"][1:])
                assert len(case["rollouts"])==r["tapes"]
                assert all(w in (0,1) and t>=case["turn"] for q in case["rollouts"] for w,t in q)
                assert bool(z["edits"])==(k=="explore")
    fit,mixed=c.align(data["anchor"],data["explore"])
    assert len(fit)==len(mixed)==r["fit_rows"]
    assert sum(z["job"][4]!=0 for z in mixed)==r["explore_rows"]
    m=json.loads(weights)
    assert c.fit(fit)==m["anchor_only"] and c.fit(mixed)==m["mixed"]
    assert c.metrics(data["hold"],m)==r["held"]
    assert c.qualifies(r["held"])==r["qualified"]

    docs=Path("docs")
    catalog={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/catalog[k]["path"]).read_bytes() for k in (c.CONTROL,"graph-imitation")]
    assert sha256(champ).hexdigest()==r["pins"]["champ"] and sha256(graph).hexdigest()==r["pins"]["graph"]
    c.init(str(docs/"runtime"),json.loads(champ),graph)
    for rows in data.values():
        usable=[z for z in rows if z["case"]]
        for z in (usable[0],usable[-1]):
            assert json.loads(json.dumps(c.collect(tuple(z["job"]))))==z
    print("Matched fit budgets, clean held split, exact models and six paired replays verified.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    audit(p.parse_args().path)
