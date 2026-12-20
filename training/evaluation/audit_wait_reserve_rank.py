"""Audit matched End, score and reserve forks."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import train_wait_reserve_rank as lab


def audit(path):
    spec=json.loads(path.read_bytes())
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_bytes())}
    config,graph=[(docs/cat[k]["path"]).read_bytes() for k in (lab.core.CONTROL,"graph-imitation")]
    for k,b in dict(champion=config,graph=graph,simulator=Path("simulator.py").read_bytes(),
                    job=Path(lab.__file__).read_bytes()).items():
        assert sha256(b).hexdigest()==spec["pins"][k]
    lab.core.core.init(str(docs/"runtime"),json.loads(config),graph)

    def artifact(key,ext):
        data=path.with_suffix(ext).read_bytes()
        assert sha256(data).hexdigest()==spec["files"][key]
        return json.loads(gzip.decompress(data) if ext.endswith(".gz") else data)

    used_boards=set()
    used_tapes=set()
    result={}
    for fold,off in (("fit",0),("hold",2000)):
        if fold+"_census" not in spec["files"]:
            assert fold=="hold" and "fit" not in spec
            break
        rows=artifact(fold+"_census",f".{fold}-census.json.gz")
        boards=set(range(lab.SEED+off,lab.SEED+off+lab.BOARDS[fold]))
        assert not used_boards.intersection(boards)
        used_boards.update(boards)
        keys=[(s,i%6,seat,b) for i,s in enumerate(sorted(boards)) for seat in range(4) for b in (False,True)]
        assert [tuple(r[k] for k in lab.KEYS) for r in rows]==keys
        coverage={}
        picks=[]
        for b in (False,True):
            qualified=[i for i,r in enumerate(rows) if r["strict"]==b and r["position"]]
            coverage[str(int(b))]=dict(games=len(qualified),boards=len({rows[i]["seed"] for i in qualified}))
            picks.append(qualified[0] if qualified else int(b))
        assert coverage==spec["coverage"][fold]
        for r in rows:
            p=r["position"]
            if p:
                assert p["moves"][0][0]=="end" and len({z[0] for z in p["moves"]})==3
                assert p["reserve"][2]>p["reserve"][1]
                assert all(x[-2]>=-.7 for x in p["features"])
        for i in picks:
            assert json.loads(json.dumps(lab.census(keys[i])))==rows[i]
        selected=lab.select(rows,fold)
        result[fold]=dict(boards=len(boards),games=len(rows),census_replays=2,menus=len(selected))
        if not selected:
            assert fold+"_labels" not in spec["files"] and not spec["gate"]
            break
        labels=artifact(fold+"_labels",f".{fold}-labels.json.gz")
        n=lab.TAPES[fold]
        for q,r in zip(selected,labels,strict=True):
            p=r["position"]
            assert {**r,"position":{k:v for k,v in p.items() if k not in ("tapes","rollouts")}}==q
            assert len(p["rollouts"])==len(set(p["tapes"]))==n
            assert used_tapes.isdisjoint(p["tapes"])
            used_tapes.update(p["tapes"])
            for ab in p["rollouts"]:
                assert len(ab)==3 and all(w in (0,1) and t>=p["turn"] for w,t in ab)
        for b in (False,True):
            i=next(i for i,r in enumerate(labels) if r["strict"]==b)
            assert json.loads(json.dumps(lab.label((selected[i],n))))==labels[i]
        if fold=="fit":
            model=artifact("model",".model.json")
            assert lab.train(labels)==model
        else:
            assert lab.passes(spec["hold"])==spec["gate"]
        assert lab.metrics(labels,model)==spec[fold]
        result[fold].update(paired_tapes=n*len(labels),label_replays=2)
    return result


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    lab.save(a.output,audit(a.input))
