"""Cross-check full factorial panel rows and package their immutable provenance."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
from specialist_interactions import FIXED,MODULES,REGIMES,build,finalists,ranks,fingerprint

def verify(r):
    p=r["rules"]["panels"]
    c=r["incumbent_config"]
    assert not r["smoke"] and r.get("decision")
    seen=set();games=0
    for k,(s,n,_) in p.items():
        b=set(range(s,s+n))
        assert not b & seen
        seen.update(b)
        if k+"_boards_raw" not in r:continue
        for name,rows in r[k+"_boards_raw"].items():
            assert [u[0] for u in rows]==list(range(s,s+n))
            assert all(len(u)==5 and 0<=u[1]<=4 and u[2]==4 and 0<=u[3]<=4 for u in rows)
            games+=4*len(rows)
    pop={k:build(c,[k]) for k in MODULES}
    assert {k:fingerprint(v) for k,v in pop.items()}==r["initial_profiles"]
    one=ranks({m:r["probe_"+m+"_boards_raw"] for m in REGIMES},MODULES)
    assert one==r["first_rank"]
    order=sorted((k for k,q in one.items() if q["eligible"]),key=lambda k:-one[k]["fitness"])
    configs=dict(finalists(c,order))
    ids={s for k in configs for s in k.split("+")}
    configs.update({k:v for k,v in pop.items() if k in ids})
    assert {k:fingerprint(v) for k,v in configs.items()}==r["second_profiles"]
    two=ranks({m:r["select_"+m+"_boards_raw"] for m in REGIMES},configs,True)
    assert two==r["second_rank"]
    expected={k:{t:two[k][t]["gain"]-sum(two[q][t]["gain"] for q in k.split("+"))
                  for t in REGIMES} for k in configs if "+" in k}
    assert r["interaction_residuals"]==expected
    for k,q in configs.items():
        assert all(q[k]==c[k] for k in FIXED)
    if r["candidate"] is not None:
        assert r["candidate"]==configs[r["selected"]] and two[r["selected"]]["eligible"]
    else:
        assert not any(q["eligible"] for q in two.values())
    if r["decision"]=="promote":
        assert r["screen"]["paired"]["gain"]>=.015
        assert r["mirror"]["paired"]["ci95"][0]>-.03
        assert r["strong"]["paired"]["gain"]>=.02 and r["strong"]["paired"]["ci95"][0]>0
        assert not any(q["unfinished"] for k in ("screen","mirror","strong") for q in r[k]["summary"].values())
    return {"games":games,"initial":len(pop),"selection":len(configs),"tested_interactions":len(expected)}

def main():
    p=ArgumentParser(description=__doc__)
    for k in ("report","audit","native","tests","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    r["verification"]=verify(r)
    r["audit"]=json.loads(a.audit.read_text())
    r["native_play"]=json.loads(a.native.read_text())
    assert (r["candidate"] is None)==r["audit"]["fallback_only"]==r["native_play"]["fallback_only"]
    assert len(r["native_play"]["games"])==4
    text=a.tests.read_text()
    assert "Ran 492 tests" in text and "OK (skipped=1)" in text
    r["tests"]={"command":"python -m unittest discover","total":492,"skipped":1}
    prefix="challenger-124-specialist-interactions"
    raw=(json.dumps({k:r.pop(k) for k in list(r) if k.endswith("_boards_raw")},separators=(",",":"),sort_keys=True)+"\n").encode()
    gz=gzip.compress(raw,compresslevel=9,mtime=0)
    path=a.out/f"{prefix}.boards.json.gz"
    path.write_bytes(gz)
    r["raw_artifact"]={"path":str(path),"bytes":len(gz),"sha256":sha256(gz).hexdigest(),
                       "uncompressed_sha256":sha256(raw).hexdigest()}
    (a.out/f"{prefix}.json").write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
    print({k:r.get(k) for k in ("decision","verification","raw_artifact")})

if __name__=="__main__":main()
