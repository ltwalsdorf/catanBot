"""Audit completed-exchange quotas, exact legal replays, and fit-only weights."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

import train_completed_exchange_context as lab


def audit(path):
    spec=json.loads(path.read_bytes())
    d=Path("docs")
    cats={x["id"]:x for x in json.loads((d/"bots.json").read_bytes())}
    anchor,graph=[(d/cats[k]["path"]).read_bytes() for k in (lab.core.CONTROL,"graph-imitation")]
    for k,v in dict(champion=anchor,graph=graph,simulator=Path("simulator.py").read_bytes(),
                     job=Path(lab.__file__).read_bytes()).items():
        assert sha256(v).hexdigest()==spec["pins"][k]
    lab.core.core.init(str(d/"runtime"),json.loads(anchor),graph)
    seen_boards=set()
    seen_tapes=set()
    model=None
    out={}
    for fold,off in (("fit",0),("hold",2000)):
        fc=fold+"_census"
        if fc not in spec["files"]:
            assert fold=="hold" and "fit" not in spec and not spec["gate"]
            break
        z=path.with_suffix(f".{fold}-census.json.gz").read_bytes()
        assert sha256(z).hexdigest()==spec["files"][fc]
        rows=json.loads(decompress(z))
        seed=spec["seed"]+off
        n=spec["boards"]
        schedule=[(seed+i,i%6,s,b) for i in range(n) for s in range(4) for b in (False,True)]
        assert [tuple(r[k] for k in lab.KEYS) for r in rows]==schedule
        boards={r["seed"] for r in rows}
        assert boards.isdisjoint(seen_boards)
        seen_boards.update(boards)
        assert lab.coverage(rows)==spec["coverage"][fold]
        selection=lab.select(rows,fold)
        samples=set()
        for s in (False,True):
            for st in lab.STAGES:
                i=next((i for i,r in enumerate(rows) if r["strict"]==s and
                        any(p["stage"]==st for p in r["menus"].values())),None)
                if i is not None:
                    samples.add(i)
        for i in samples:
            assert json.loads(json.dumps(lab.census(schedule[i])))==rows[i]
        out[fold]=dict(source_games=len(rows),boards=n,scheduled=len(selection),census_replays=len(samples))
        fl=fold+"_labels"
        if not selection:
            assert fl not in spec["files"] and not spec["gate"]
            break
        z=path.with_suffix(f".{fold}-labels.json.gz").read_bytes()
        assert sha256(z).hexdigest()==spec["files"][fl]
        rows=json.loads(decompress(z))
        t=spec["tapes"][fold]
        for a,b in zip(selection,rows,strict=True):
            p=b["position"]
            assert {**b,"position":{k:v for k,v in p.items() if k not in ("tapes","rollouts")}}==a
            assert b["bucket"]==p["stage"]+":"+p["family"]
            assert len(p["h"])==18 and all(-1<=x<=1 for x in p["h"])
            assert bool(any(p["h"][:3]))==(p["stage"]=="receipt")
            if p["stage"]=="quiet":
                assert not any(p["h"])
            kinds=[z[0] for z in p["actions"]]
            assert kinds[0]!=kinds[1] and ("end" in kinds)==(p["family"]=="wait")
            assert p["direction"]==">".join(kinds)
            assert len(p["rollouts"])==len(set(p["tapes"]))==t and not seen_tapes.intersection(p["tapes"])
            seen_tapes.update(p["tapes"])
            assert all(len(z)==2 and all(w in (0,1) and t1>=p["turn"] for w,t1 in z) for z in p["rollouts"])
        count=0
        for s in (False,True):
            for st in lab.STAGES:
                i=next(i for i,r in enumerate(rows) if r["strict"]==s and r["position"]["stage"]==st)
                assert json.loads(json.dumps(lab.label((selection[i],t))))==rows[i]
                count+=1
        if fold=="fit":
            raw=path.with_suffix(".model.json").read_bytes()
            assert sha256(raw).hexdigest()==spec["files"]["model"]
            model=json.loads(raw)
            assert lab.fit_models(rows)==model
            assert all(h["fit_positions"]==len(rows) for h in model.values())
            assert len(model["plain"]["weights"])+18==len(model["receipts"]["weights"])==len(model["permuted"]["weights"])
        assert lab.metrics(rows,model)==spec[fold]
        out[fold].update(paired_tapes=t*len(rows),label_replays=count)
    return out


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    lab.save(a.output,audit(a.input))
