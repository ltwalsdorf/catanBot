"""Check shortlist support, matched branches, equal label budgets, and exact replays."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

import train_roll_portfolio_shortlist as lab
import train_paid_portfolio_fit as paid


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
            assert (acts[0][0]=="end")== (b["bucket"]=="exchange")
            assert p["legal_count"]>=4 and max(p["scores"])<100
            q=p["breadth"]
            assert all(0<=tail<=mean<=3 for mean,tail in q)
            assert q[1][0]>=max(q[2][0],q[3][0]) and q[3][1]>q[2][1]
            assert p["scores"][2]>=p["scores"][3]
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
    report=path.with_suffix(".paid-fit-report.json")
    if report.exists():
        spec=json.loads(report.read_bytes())
        assert not r["gate"] and "hold" not in out
        raw=path.with_suffix(".fit-census.json.gz").read_bytes()
        assert sha256(raw).hexdigest()==spec["source"]
        picks=paid.select(json.loads(decompress(raw)))
        raw=path.with_suffix(".paid-fit-labels.json.gz").read_bytes()
        assert sha256(raw).hexdigest()==spec["labels"]
        rows=json.loads(decompress(raw))
        t=spec["tapes"]
        assert len(rows)==len(picks)==2*paid.CAP and t==paid.TAPES
        assert spec["unused_hold_base"]==lab.SEED+2000
        assert sha256(Path(paid.__file__).read_bytes()).hexdigest()==spec["fit_job"]
        for u,row in zip(picks,rows,strict=True):
            p=row["position"]
            assert {**row,"position":{k:v for k,v in p.items() if k not in ("tapes","rollouts")}}==u
            assert p["actions"][0][0]!="end" and len({str(a) for a in p["actions"]})==4
            assert p["breadth"][3][1]>p["breadth"][2][1]
            assert len(set(p["tapes"]))==len(p["rollouts"])==t and not all_tapes.intersection(p["tapes"])
            all_tapes.update(p["tapes"])
            assert all(len(x)==4 and all(w in (0,1) and turn>=p["turn"] for w,turn in x)
                       for x in p["rollouts"])
        for i in (0,paid.CAP):
            assert json.loads(json.dumps(lab.label((picks[i],t))))==rows[i]
        raw=path.with_suffix(".paid-fit-model.json").read_bytes()
        assert sha256(raw).hexdigest()==spec["model"]
        m=json.loads(raw)
        assert lab.fit_heads(rows)==m and lab.metrics(rows,m)==spec["fit"]
        assert all(v["fit_positions"]==len(rows)*2 for v in m.values())
        out["paid_fit"]=dict(positions=len(rows),paired_tapes=len(all_tapes),label_replays=2,
                             held_outcomes_used=False)
    return out


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--input",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    lab.save(a.output,audit(a.input))
