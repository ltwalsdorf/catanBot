"""Audit frozen policy schedule, matches, fit, trace equivalence, and held metrics."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from statistics import mean
from train_planning_v2 import ci
import gzip
from hashlib import sha256
import json
from pathlib import Path
import train_temporary_pressure_router as lab


def audit(path):
    report=json.loads(path.read_bytes())
    d=Path("docs")
    catalog={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    champ,graph,old=[(d/catalog[k]["path"]).read_bytes() for k in
                     (lab.prior.CONTROL,"graph-imitation",lab.PREDECESSOR)]
    for k,z in dict(champion=champ,graph=graph,predecessor=old,
                    simulator=Path("simulator.py").read_bytes(),job=Path(lab.__file__).read_bytes()).items():
        assert sha256(z).hexdigest()==report["pins"][k],k
    assert lab.compatible(json.loads(champ),json.loads(old))
    lab.initialize(str(d/"runtime"),json.loads(champ),graph,json.loads(old))
    result={}
    used=set()
    model=None
    for fold,off in (("fit",0),("hold",2000)):
        if fold not in report["hashes"]:
            assert fold=="hold" and not report["passed"] and min(report["fit_support"].values())<20
            break
        data=path.with_suffix(f".{fold}.json.gz").read_bytes()
        assert sha256(data).hexdigest()==report["hashes"][fold]
        rows=json.loads(gzip.decompress(data))
        n=report["boards"][fold]
        seed=report["seed"]+off
        boards=set(range(seed,seed+n))
        assert used.isdisjoint(boards)
        used.update(boards)
        expected=[(seed+i,i%6,s,b) for i in range(n) for s in range(4) for b in (False,True)]
        assert [tuple(r[k] for k in ("seed","order","seat","strict")) for r in rows]==expected
        for r in rows:
            assert len(r["stats"])==len(r["outcomes"])==len(r["traces"])==3
            assert (r["trigger"] is None)==(r["x"] is None)
            w0,e0,t0=r["outcomes"][0]
            assert e0==0
            for i,(w,e,t) in enumerate(r["outcomes"]):
                assert w in (0,1) and t>0 and 0<=e<=lab.BUDGET
                windows,press,used_turns,restores=r["stats"][i]
                assert e==used_turns and 0<=press<=windows<=lab.WINDOW and 0<=restores<=used_turns
                if not e or r["traces"][i]==r["traces"][0]:
                    assert r["traces"][i]==r["traces"][0] and (w,t)==(w0,t0)
        replays=0
        for b in (False,True):
            for should_change in (False,True):
                i=next((i for i,r in enumerate(rows) if r["strict"]==b and
                        (r["traces"][0]!=r["traces"][2])==should_change),None)
                if i is not None:
                    copy=json.loads(json.dumps(lab.match(expected[i])))
                    assert copy==rows[i]
                    replays+=1
        if fold=="fit" and min(report["fit_support"].values())>=20:
            raw=path.with_suffix(".model.json").read_bytes()
            assert sha256(raw).hexdigest()==report["model_sha256"]
            model=json.loads(raw)
            assert lab.fit(rows)==model
        if model is not None:
            assert lab.metrics(rows,model)==report[fold]
        effects={}
        if model is not None:
            picks=lab.assign(rows,model)
            for strict in (False,True):
                table={}
                for label,fixed in (("calendar",1),("pressure",2),("router",None)):
                    group=defaultdict(list)
                    dose=Counter()
                    changed=0
                    for r,z in zip(rows,picks,strict=True):
                        if r["strict"]!=strict:
                            continue
                        j=fixed if fixed is not None else z
                        candidate,base=r["outcomes"][j],r["outcomes"][0]
                        group[r["seed"]].append(candidate[0]-base[0])
                        dose[candidate[1]]+=1
                        changed+=r["traces"][j]!=r["traces"][0]
                    values=[mean(group[k]) for k in sorted(group)]
                    table[label]=dict(gain=mean(values),paired_board_ci95=ci(values),
                                      trace_changes=changed,borrowed_turn_counts=dict(dose))
                effects[str(int(strict))]=table
        result[fold]=dict(matched_games=len(rows),boards=n,exact_replays=replays,effects=effects)
    return result


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    lab.save(a.output,audit(a.input))
