"""Audit the fresh-board nearest-neighbor comparison and matched continuations."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import train_neighborhood_move_rank as lab


def audit(path):
    spec=json.loads(path.read_bytes())
    m=lab.menus
    docs=Path("docs")
    cat={z["id"]:z for z in json.loads((docs/"bots.json").read_bytes())}
    control,graph=[(docs/cat[k]["path"]).read_bytes() for k in (lab.CORE.CONTROL,"graph-imitation")]
    for k,b in dict(champion=control,graph=graph,simulator=Path("simulator.py").read_bytes(),
                    job=Path(lab.__file__).read_bytes()).items():
        assert sha256(b).hexdigest()==spec["pins"][k],k
    lab.CORE.core.init(str(docs/"runtime"),json.loads(control),graph)

    def artifact(key,ext):
        data=path.with_suffix(ext).read_bytes()
        assert sha256(data).hexdigest()==spec["files"][key]
        return json.loads(gzip.decompress(data) if ext.endswith(".gz") else data)

    seen_boards=set()
    seen_tapes=set()
    result={}
    for fold,offset in (("fit",0),("hold",2000)):
        if fold+"_census" not in spec["files"]:
            assert fold=="hold" and "fit" not in spec
            break
        rows=artifact(fold+"_census",f".{fold}-census.json.gz")
        boards=set(range(lab.SEED+offset,lab.SEED+offset+m.BOARDS))
        assert seen_boards.isdisjoint(boards)
        seen_boards.update(boards)
        keys=[(board,i%6,seat,strict) for i,board in enumerate(sorted(boards))
              for seat in range(4) for strict in (False,True)]
        assert [tuple(r[k] for k in m.KEYS) for r in rows]==keys
        assert m.coverage(rows)==spec["coverage"][fold]
        for i in (0,1):
            assert json.loads(json.dumps(m.census(keys[i])))==rows[i]
        picked=m.select(rows,fold)
        result[fold]=dict(boards=len(boards),games=len(rows),census_replays=2,menus=len(picked))
        if not picked:
            assert not spec["gate"] and fold+"_labels" not in spec["files"]
            break
        labels=artifact(fold+"_labels",f".{fold}-labels.json.gz")
        n=m.TAPES[fold]
        for r,pick in zip(labels,picked,strict=True):
            p=r["position"]
            assert {**r,"position":{k:v for k,v in p.items() if k not in ("tapes","rollouts")}}==pick
            assert p["actions"][0][0]!=p["actions"][1][0]
            assert len(p["rollouts"])==len(set(p["tapes"]))==n
            assert not seen_tapes.intersection(p["tapes"])
            seen_tapes.update(p["tapes"])
            for ab in p["rollouts"]:
                assert len(ab)==2 and all(w in (0,1) and t>=p["turn"] for w,t in ab)
        for strict in (False,True):
            i=next(i for i,r in enumerate(labels) if r["strict"]==strict)
            assert json.loads(json.dumps(m.label((picked[i],n))))==labels[i]
        if fold=="fit":
            model=artifact("model",".model.json")
            assert lab.train(labels)==model
        else:
            assert all(r["board"] not in boards for r in model["bank"])
            assert lab.clears_gate(spec["hold"])==spec["gate"]
        assert lab.evaluate(labels,model)==spec[fold]
        result[fold].update(paired_tapes=n*len(labels),label_replays=2)
    return result


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    lab.save(a.output,audit(a.input))
