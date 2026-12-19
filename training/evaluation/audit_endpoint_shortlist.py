"""Check shortlist support, matched branches, equal label budgets, and exact replays."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

import train_endpoint_shortlist as lab


def audit(path):
    r=json.loads(path.read_bytes())
    root=Path("docs")
    cat={x["id"]:x for x in json.loads((root/"bots.json").read_bytes())}
    config,graph=[(root/cat[k]["path"]).read_bytes() for k in (lab.core.CONTROL,"graph-imitation")]
    for k,v in dict(champion=config,graph=graph,simulator=Path("simulator.py").read_bytes(),
                   job=Path(lab.__file__).read_bytes()).items():
        assert sha256(v).hexdigest()==r["pins"][k]
    lab.core.core.init(str(root/"runtime"),json.loads(config),graph)
    all_boards=set()
    all_tapes=set()
    model=None
    out={}
    for fold,offset in (("fit",0),("hold",2000)):
        key=fold+"_census"
        if key not in r["files"]:
            assert fold=="hold" and "fit" not in r and not r["gate"]
            break
        data=path.with_suffix(f".{fold}-census.json.gz").read_bytes()
        assert sha256(data).hexdigest()==r["files"][key]
        rows=json.loads(decompress(data))
        seed=r["seed"]+offset
        n=r["boards"]
        keys=[(seed+i,i%6,p,b) for i in range(n) for p in range(4) for b in (False,True)]
        assert [tuple(q[k] for k in lab.KEYS) for q in rows]==keys
        boards={q["seed"] for q in rows}
        assert all_boards.isdisjoint(boards)
        all_boards.update(boards)
        assert lab.coverage(rows)==r["counts"][fold]
        samples=set()
        for strict in (False,True):
            for bucket in ("exchange","build"):
                i=next((i for i,q in enumerate(rows) if q["strict"]==strict and bucket in q["menus"]),None)
                if i is not None:
                    samples.add(i)
            if not any(rows[i]["strict"]==strict for i in samples):
                samples.add(next(i for i,q in enumerate(rows) if q["strict"]==strict))
        for i in samples:
            assert json.loads(json.dumps(lab.census(keys[i])))==rows[i]
        plan=lab.select(rows,fold)
        out[fold]=dict(source_games=len(rows),boards=n,census_replays=len(samples),positions=len(plan))
        if not plan:
            assert fold+"_labels" not in r["files"] and not r["gate"]
            break
        data=path.with_suffix(f".{fold}-labels.json.gz").read_bytes()
        assert sha256(data).hexdigest()==r["files"][fold+"_labels"]
        labels=json.loads(decompress(data))
        assert len(plan)==len(labels)
        t=r["tapes"][fold]
        for a,b in zip(plan,labels,strict=True):
            p=b["position"]
            assert {**b,"position":{k:x for k,x in p.items() if k not in ("tapes","rollouts")}}==a
            acts=p["actions"]
            assert len({str(m) for m in acts})==4
            assert all(lab.group(m[0])==p["family"] for m in acts[1:])
            assert lab.group(acts[0][0])!=p["family"]
            assert p["distances"][2]>=p["distances"][1]>0
            assert len(set(p["tapes"]))==len(p["rollouts"])==t and not all_tapes.intersection(p["tapes"])
            all_tapes.update(p["tapes"])
            assert all(len(z)==4 and all(w in (0,1) and turn>=p["turn"] for w,turn in z) for z in p["rollouts"])
        count=0
        for strict in (False,True):
            for bucket in ("exchange","build"):
                i=next(i for i,q in enumerate(labels) if q["strict"]==strict and q["bucket"]==bucket)
                assert json.loads(json.dumps(lab.label((plan[i],t))))==labels[i]
                count+=1
        if fold=="fit":
            data=path.with_suffix(".model.json").read_bytes()
            assert sha256(data).hexdigest()==r["files"]["model"]
            model=json.loads(data)
            assert lab.fit_heads(labels)==model
            assert all(x["fit_positions"]==2*len(labels) for x in model.values())
        assert lab.metrics(labels,model)==r[fold]
        out[fold].update(paired_tapes=len(labels)*t,label_replays=count)
    return out


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--input",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    lab.save(a.output,audit(a.input))
