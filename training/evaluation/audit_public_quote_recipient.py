"""Recompute the quote-policy archive, including exact sampled match replay."""
from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

import train_public_quote_recipient as lab


def audit(path):
    spec=json.loads(path.read_bytes())
    docs=Path("docs")
    catalog={x["id"]:x for x in json.loads((docs/"bots.json").read_bytes())}
    champion,graph=[(docs/catalog[k]["path"]).read_bytes()
                    for k in (lab.prior.CONTROL,"graph-imitation")]
    for k,data in dict(champion=champion,graph=graph,simulator=Path("simulator.py").read_bytes(),
                       job=Path(lab.__file__).read_bytes()).items():
        assert sha256(data).hexdigest()==spec["pins"][k],k
    lab.prior.base.init(str(docs/"runtime"),json.loads(champion),graph)
    model=None
    used=set()
    out={}
    for fold,off in (("fit",0),("hold",2000)):
        if fold not in spec["hashes"]:
            assert fold=="hold" and min(spec["fit_support"].values())<20 and not spec["passed"]
            break
        data=path.with_suffix(f".{fold}.json.gz").read_bytes()
        assert sha256(data).hexdigest()==spec["hashes"][fold]
        rows=json.loads(gzip.decompress(data))
        n=spec["boards"][fold]
        seed=spec["seed"]+off
        boards=set(range(seed,seed+n))
        assert boards.isdisjoint(used)
        used.update(boards)
        expected=[(seed+i,i%6,p,b) for i in range(n) for p in range(4) for b in (False,True)]
        keys=("seed","order","seat","strict")
        assert [tuple(r[k] for k in keys) for r in rows]==expected
        support=Counter()
        for r in rows:
            a,b,c=r["outcomes"]
            assert all(z[0] in (0,1) and z[1] in (0,1) and z[2]>0 for z in (a,b,c))
            assert a[1]==0 and all(sum(z)<=1 for z in r["stats"])
            t=r["trigger"]
            assert (r["x"] is None)==(t is None)
            if t is None:
                assert a==b==c and len(set(r["traces"]))==1
            else:
                _,_,j,k,l,give,take=t
                assert r["seat"] not in (j,k,l) and j not in (k,l)
                assert sum(give)==sum(take)==1 and b[1]==c[1]==1
                if k==l:
                    assert b==c and r["traces"][1]==r["traces"][2]
                support[str(int(r["strict"]))]+=1
                support[f'distinct/{int(r["strict"])}']+=k!=l
        samples=[i for b in (False,True) for trigger in (False,True)
                 for i in [next((i for i,r in enumerate(rows) if r["strict"]==b
                                 and bool(r["trigger"])==trigger),None)] if i is not None]
        for i in samples:
            regenerated=json.loads(json.dumps(lab.match(expected[i])))
            assert regenerated==rows[i]
        out[fold]=dict(matched_games=len(rows),boards=n,live_clock_support=dict(support),exact_replays=len(samples))
        if fold=="fit":
            assert spec["fit_support"]=={k:support[k] for k in ("0","1")}
            if min(spec["fit_support"].values())>=20:
                data=path.with_suffix(".model.json").read_bytes()
                assert sha256(data).hexdigest()==spec["model_sha256"]
                model=json.loads(data)
                assert lab.fit(rows)==model
        if model is not None:
            assert lab.metrics(rows,model)==spec[fold]
    return out


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    lab.save(a.output,audit(a.input))
