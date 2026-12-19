"""Verify transfer archive role separation, exact menus, fits, and held scores."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path

import train_mirror_menu_transfer as lab


def audit(path):
    report=json.loads(path.read_bytes())
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_bytes())}
    incumbent,graph=[(docs/cat[k]["path"]).read_bytes() for k in (lab.menus.CONTROL,"graph-imitation")]
    for k,data in dict(champion=incumbent,graph=graph,simulator=Path("simulator.py").read_bytes(),
                       job=Path(lab.__file__).read_bytes()).items():
        assert sha256(data).hexdigest()==report["pins"][k],k
    lab.menus.core.init(str(docs/"runtime"),json.loads(incumbent),graph)
    model=None
    seen_boards=set()
    seen_tapes=set()
    results={}
    for fold,shift in (("fit",0),("hold",2000)):
        fkey=fold+"_census"
        if fkey not in report["files"]:
            assert fold=="hold" and "fit" not in report and not report["gate"]
            break
        data=path.with_suffix(f".{fold}-census.json.gz").read_bytes()
        assert sha256(data).hexdigest()==report["files"][fkey]
        rows=json.loads(gzip.decompress(data))
        n=report["boards"][fold]
        seed=report["seed"]+shift
        expected=[(seed+i,i%6,p,m,s) for i in range(n) for p in range(4) for m,s in lab.GROUPS]
        assert [tuple(r[k] for k in lab.KEYS) for r in rows]==expected
        boards={r["seed"] for r in rows}
        assert not boards&seen_boards
        seen_boards.update(boards)
        cov=lab.coverage(rows)
        assert cov==report["coverage"][fold]
        if fold=="fit":
            dirs=[d for d in sorted(cov,key=lambda k:(-min(cov[k]),k))
                  if min(cov[d])>=report["quotas"]["fit"]][:2]
            assert dirs==report["directions"]
        chosen=lab.schedule(rows,report["directions"],report["quotas"][fold])
        results[fold]=dict(source_games=len(rows),boards=n,positions=0,replays=0)
        labelkey=fold+"_labels"
        if labelkey not in report["files"]:
            assert len(report["directions"])<2 or not chosen
            assert not report["gate"]
            break
        data=path.with_suffix(f".{fold}-labels.json.gz").read_bytes()
        assert sha256(data).hexdigest()==report["files"][labelkey]
        labels=json.loads(gzip.decompress(data))
        assert len(labels)==len(chosen)
        keys=set()
        tapes=report["tapes"][fold]
        for c,r in zip(chosen,labels,strict=True):
            key=tuple(r[k] for k in lab.KEYS)
            assert key not in keys
            keys.add(key)
            p=r["position"]
            assert {**r,"position":{k:v for k,v in p.items() if k not in ("tapes","rollouts")}}==c
            assert p["actions"][0][0]+">"+p["actions"][1][0]==r["direction"]
            assert len(set(p["tapes"]))==len(p["rollouts"])==tapes
            assert not seen_tapes.intersection(p["tapes"])
            seen_tapes.update(p["tapes"])
            assert all(len(z)==2 and all(w in (0,1) and t>=p["turn"] for w,t in z) for z in p["rollouts"])
        for m,s in lab.GROUPS:
            i=next(i for i,r in enumerate(labels) if (r["mirror"],r["strict"])==(m,s))
            regenerated=json.loads(json.dumps(lab.label((chosen[i],tapes))))
            assert regenerated==labels[i]
        if fold=="fit":
            data=path.with_suffix(".model.json").read_bytes()
            assert sha256(data).hexdigest()==report["files"]["model"]
            model=json.loads(data)
            assert model==lab.fit_heads(labels)
            assert len({k["fit_positions"] for k in model["heads"].values()})==1
        assert lab.metrics(labels,model)==report[fold]
        results[fold].update(positions=len(labels),paired_rollouts=len(labels)*tapes,replays=len(lab.GROUPS))
    return results


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    lab.save(a.output,audit(a.input))
