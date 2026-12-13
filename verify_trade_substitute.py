"""Verify trade-substitute labels on both folds and replay independent source rows."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from fit_trade_substitute import draw
from planning_trade_substitute import FEATURES,configure
from train_trade_substitute import init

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
    p.add_argument("--coverage",type=Path,required=True)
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
        turn,offer,cancel,confirm,features,old,new=sample
        assert 0<=turn<=124 and p==turn%4
        assert p in offer[:2] and offer[0]!=offer[1]
        give,take=offer[2:] if p==offer[0] else reversed(offer[2:])
        assert sum(give)>=sum(take)>0
        assert len(features)==len(FEATURES) and all(map(isfinite,features))
        for line in (cancel,confirm):
            assert len(line) in (1,2) and line[-1][0] in ("city","settlement")
            if len(line)==2:assert line[0][0]=="bank"
        assert len(old)==len(new)==5
        for q in [*old,*new]:
            own,vp,yield_,ys,hand,rhand,winner=q
            assert all(map(isfinite,q[:-1])) and 0<=hand<=95 and 0<=rhand<=95
            assert winner is None or winner in range(4)
        c["paired_continuations"]+=5
        c["different_own_points"]+=sum(x[0]!=y[0] for x,y in zip(old,new))
        c["different_rival_points"]+=sum(x[1]!=y[1] for x,y in zip(old,new))
        c["different_hands"]+=sum(x[4:6]!=y[4:6] for x,y in zip(old,new))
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
    r["independent_coverage"]=json.loads(a.coverage.read_text())
    assert "Ran 486 tests" in a.tests.read_text() and "OK (skipped=1)" in a.tests.read_text()
    r["tests"]={"command":"python -m unittest discover","total":486,"skipped":1}
    if r["candidate"] is not None:
        configure(r["candidate"]["trade_substitute"])
        assert r["diagnostics"]["profiles"][r["selected"]]["eligible"]
    assert len(r["native_play"]["games"])==4
    if r["decision"]=="promote":
        assert r["screen"]["paired"]["gain"]>=.015
        assert r["strong"]["paired"]["gain"]>=.02 and r["strong"]["paired"]["ci95"][0]>0
        assert r["mirror"]["paired"]["ci95"][0]>-.03
        assert not any(y["unfinished"] for k in ("screen","strong","mirror") for y in r[k]["summary"].values())
    else:
        assert r["audit"]["fallback_only"]==(r["candidate"] is None)
    prefix="challenger-122-trade-substitute"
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
