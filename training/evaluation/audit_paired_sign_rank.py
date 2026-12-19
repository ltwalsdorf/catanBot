"""Audit paired-sign experiment split, legality, targets and frozen heads."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import train_paired_sign_rank as job
import train_phase_adapter_rank as lab


def audit(path):
    spec=json.loads(path.read_bytes())
    d=Path("docs")
    cats={x["id"]:x for x in json.loads((d/"bots.json").read_bytes())}
    anchor,graph=[(d/cats[k]["path"]).read_bytes() for k in (lab.core.CONTROL,"graph-imitation")]
    for k,v in dict(champion=anchor,graph=graph,simulator=Path("simulator.py").read_bytes(),
                     job=Path(job.__file__).read_bytes(),panel=Path(lab.__file__).read_bytes()).items():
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
        t=spec["tapes"]
        assert t == job.TAPES
        for a,b in zip(selection,rows,strict=True):
            p=b["position"]
            assert {**b,"position":{k:v for k,v in p.items() if k not in ("tapes","rollouts")}}==a
            assert b["bucket"]==p["stage"]+":"+p["family"]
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
            assert job.fit(rows)==model
            # Independently solve augmented least squares, with targets rebuilt from raw wins.
            x=np.asarray([r["position"]["x"] for r in rows])
            a=np.c_[np.ones(len(x)), (x-x.mean(axis=0))/np.maximum(.1,x.std(axis=0))]
            y=[]
            for r in rows:
                d=[b[0]-a[0] for a,b in r["position"]["rollouts"]]
                left,right=sum(d[:t//2]),sum(d[t//2:])
                stable=(min(left,right) if min(left,right)>0 else
                        max(left,right) if max(left,right)<0 else 0)
                y.append(((left+right)/t,2*stable/t))
            n=a.shape[1]
            penalty=np.diag(np.sqrt([.0875]+[.35]*(n-1)))
            w=np.linalg.lstsq(np.vstack([a/len(a)**.5,penalty]),
                             np.vstack([np.asarray(y)/len(a)**.5,np.zeros((n,2))]),rcond=None)[0]
            assert np.allclose(w,np.asarray([model["pooled"],model["repeat"]]).T,atol=1e-11,rtol=0)
            norm=np.linalg.norm(a@w,axis=0)
            factor=min(8.,norm[0]/norm[1]) if norm[1]>0 else 1.
            assert np.isclose(factor,model["repeat_factor"],atol=1e-10)
        assert job.metrics(rows,model)==spec[fold]
        for m in spec[fold].values():
            assert m["repeat_edits"]==m["pooled_same_count_edits"]
            assert m["repeat_lift"]==m["repeat_first"]+m["repeat_second"]
        if fold=="hold":
            assert job.gate(spec[fold])==spec["gate"]
        out[fold].update(paired_tapes=t*len(rows),label_replays=count)
    return out


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    lab.save(a.output,audit(a.input))
