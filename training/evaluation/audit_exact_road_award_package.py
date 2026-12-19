"""Audit exact two-road award and matched terminal comparisons."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import train_exact_road_award_package as lab


def audit(path):
    spec=json.loads(path.read_bytes())
    docs=Path("docs")
    cat={z["id"]:z for z in json.loads((docs/"bots.json").read_bytes())}
    control,graph=[(docs/cat[k]["path"]).read_bytes() for k in (lab.core.CONTROL,"graph-imitation")]
    for k,b in dict(champion=control,graph=graph,simulator=Path("simulator.py").read_bytes(),
                    job=Path(lab.__file__).read_bytes()).items():
        assert sha256(b).hexdigest()==spec["pins"][k],k
    lab.core.core.init(str(docs/"runtime"),json.loads(control),graph)
    used_boards=set()
    used_tapes=set()
    model=None
    result={}
    for fold,offset in (("fit",0),("hold",2000)):
        k=fold+"_census"
        if k not in spec["files"]:
            assert fold=="hold" and "fit" not in spec
            break
        data=path.with_suffix(f".{fold}-census.json.gz").read_bytes()
        assert sha256(data).hexdigest()==spec["files"][k]
        rows=json.loads(gzip.decompress(data))
        seed=spec["seed"]+offset
        boards=set(range(seed,seed+spec["boards"]))
        assert boards.isdisjoint(used_boards)
        used_boards.update(boards)
        keys=[(seed+i,i%6,p,b) for i in range(spec["boards"]) for p in range(4) for b in (False,True)]
        assert [tuple(r[k] for k in lab.KEYS) for r in rows]==keys
        counts={}
        samples=[]
        for strict in (False,True):
            available=[i for i,r in enumerate(rows) if r["strict"]==strict and r["position"] is not None]
            counts[str(int(strict))]=dict(games=len(available),boards=len({rows[i]["seed"] for i in available}))
            i=available[0] if available else next(i for i,r in enumerate(rows) if r["strict"]==strict)
            samples.append(i)
        assert counts==spec["counts"][fold]
        for i in samples:
            assert json.loads(json.dumps(lab.census(keys[i])))==rows[i]
        picked=lab.schedule(rows,fold)
        result[fold]=dict(games=len(rows),boards=len(boards),census_replays=len(samples),menus=len(picked))
        if not picked:
            assert fold+"_labels" not in spec["files"] and not spec["gate"]
            break
        data=path.with_suffix(f".{fold}-labels.json.gz").read_bytes()
        assert sha256(data).hexdigest()==spec["files"][fold+"_labels"]
        labels=json.loads(gzip.decompress(data))
        assert len(labels)==len(picked)
        t=spec["tapes"][fold]
        for q,r in zip(picked,labels,strict=True):
            p=r["position"]
            assert {**r,"position":{k:v for k,v in p.items() if k not in ("tapes","rollouts")}}==q
            assert len(p["moves"])==3 and [x[0] for x in p["moves"][1:]]==["road","road"]
            assert p["moves"][1]!=p["moves"][2] and p["second_holder"]==r["seat"]
            if p["defending"]:
                assert p["margins"][0]<=1 and p["margins"][1]<2<=p["margins"][2]
            else:
                assert p["first_holder"]!=r["seat"]
            assert len(p["rollouts"])==len(set(p["tapes"]))==t and not used_tapes.intersection(p["tapes"])
            used_tapes.update(p["tapes"])
            for z in p["rollouts"]:
                assert len(z)==3 and all(w in (0,1) and turn>=p["turn"] for w,turn in z)
                if p["moves"][0]==p["moves"][1]:
                    assert z[0]==z[1]
        for strict in (False,True):
            i=next(i for i,r in enumerate(labels) if r["strict"]==strict)
            assert json.loads(json.dumps(lab.label((picked[i],t))))==labels[i]
        if fold=="fit":
            data=path.with_suffix(".model.json").read_bytes()
            assert sha256(data).hexdigest()==spec["files"]["model"]
            model=json.loads(data)
            assert lab.models(labels)==model
        assert lab.metrics(labels,model)==spec[fold]
        result[fold].update(paired_tapes=t*len(labels),label_replays=2)
    return result


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    lab.save(a.output,audit(a.input))
