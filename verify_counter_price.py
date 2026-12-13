"""Verify counter-price labels on both folds and replay independent source rows."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from fit_counter_price import draw
from planning_counter_price import FEATURES,configure
from train_counter_price import init

def lists(x):
    if isinstance(x,(tuple,list)):return [lists(y) for y in x]
    return x

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--native",type=Path,required=True)
    p.add_argument("--tests",type=Path,required=True)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    assert r.get("decision") and not r["smoke"]
    rows=r["labels_raw"]
    ids={(s+i,i,p,strict) for s,n,strict in r["calibration_schedule"].values()
         for i in range(n) for p in range(4)}
    assert len(rows)==len(ids) and {tuple(row[:4]) for row in rows}==ids
    cases={};c=Counter();boards={}
    for seed,i,p,strict,sample in rows:
        if sample is None:continue
        held=i%4==0
        turn,a0,b,x,y,old,new,choices=sample
        assert a0[0]==b[0]=="counter" and a0[1][:2]==b[1][:2]
        assert sum(b[1][1])==sum(a0[1][1])==1 and a0[1][0]!=p
        assert sorted((sum(a0[1][2]),sum(b[1][2])))==[2,3]
        assert sum(abs(t-u) for t,u in zip(a0[1][2],b[1][2]))==1
        assert 0<=turn<=125 and 1<=choices<=3
        assert len(x)==len(y)==len(FEATURES) and all(map(isfinite,(*x,*y)))
        assert len(old)==len(new)==5
        for q in [*old,*new]:
            a1,complete,own,rival,own_build,rival_build,winner=q
            assert a1 in ("reject","accept","counter") and complete in (0,1)
            assert all(map(isfinite,q[1:]))
            assert own_build>=0 and rival_build>=0 and winner in (-.6,0.,1.)
        c["paired_continuations"]+=5
        c["different_response"]+=sum(x[0]!=y[0] for x,y in zip(old,new))
        c["different_completion"]+=sum(x[1]!=y[1] for x,y in zip(old,new))
        c["completed_base"]+=sum(z[1] for z in old)
        c["completed_alternative"]+=sum(z[1] for z in new)
        c["held" if held else "fit"]+=1
        if seed in boards:assert boards[seed]==held
        boards[seed]=held
        cases.setdefault((held,strict,p%2),[seed,i,p,strict,sample])
    assert c["held"]==r["fit_counts"]["held"] and c["fit"]==r["fit_counts"]["train"]
    b={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/b["graph-imitation"]["path"]).read_bytes()
    picked=list(cases.values())
    with ProcessPoolExecutor(max_workers=7,initializer=init,
         initargs=(str(a.pages/"runtime"),r["incumbent_config"],graph)) as pool:
        for source,replayed in zip(picked,pool.map(draw,[tuple(t[:4]) for t in picked])):
            assert source==lists(replayed)
    c["replayed_cases"]=len(picked)
    r["audit"]=json.loads(a.audit.read_text())
    r["native_play"]=json.loads(a.native.read_text())
    r["verification"]=dict(c)
    assert "Ran 483 tests" in a.tests.read_text() and "OK (skipped=1)" in a.tests.read_text()
    r["tests"]={"command":"python -m unittest discover","total":483,"skipped":1}
    if r["candidate"] is not None:
        configure(r["candidate"]["counter_price"])
        assert r["diagnostics"]["profiles"][r["selected"]]["eligible"]
    assert len(r["native_play"]["games"])==4
    if r["decision"]=="promote":
        assert r["screen"]["paired"]["gain"]>=.015
        assert r["strong"]["paired"]["gain"]>=.02 and r["strong"]["paired"]["ci95"][0]>0
        assert r["mirror"]["paired"]["ci95"][0]>-.03
        assert not any(y["unfinished"] for k in ("screen","strong","mirror") for y in r[k]["summary"].values())
    else:
        assert r["audit"]["fallback_only"]==(r["candidate"] is None)
    prefix="challenger-121-counter-price"
    for suffix,keys in (("paired",["labels_raw"]),("boards",[k for k in r if k.endswith("_boards_raw")])):
        if not keys:continue
        raw=(json.dumps({k:r.pop(k) for k in keys},separators=(",",":"),sort_keys=True)+"\n").encode()
        data=gzip.compress(raw,compresslevel=9,mtime=0)
        path=a.out/f"{prefix}.{suffix}.json.gz"
        path.write_bytes(data)
        r.setdefault("raw_artifacts",{})[suffix]={"path":str(path),"bytes":len(data),"sha256":sha256(data).hexdigest(),
               "uncompressed_sha256":sha256(raw).hexdigest()}
    (a.out/f"{prefix}.json").write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
    print({k:r.get(k) for k in ("decision","fit_counts","raw_artifacts","verification")})

if __name__=="__main__":main()
