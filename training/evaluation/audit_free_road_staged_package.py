"""Audit coverage, model, paired data, and outcome aggregation for Ch397."""
from pathlib import Path
import gzip
import json
from hashlib import sha256
import sys

from train_free_road_staged_package import fit,metrics,TAPES


def audit(path):
    r=json.loads(path.read_text())
    here=Path("training/jobs/train_free_road_staged_package.py")
    assert sha256(here.read_bytes()).hexdigest() == r["pins"]["job"]
    inputs={}
    assert sha256(Path("training/jobs/train_free_road_staged_package.py").read_bytes()).hexdigest()==r["pins"]["job"]
    for k,h in r["hashes"].items():
        raw=path.with_suffix(f".{k}.json.gz").read_bytes()
        assert sha256(raw).hexdigest()==h
        inputs[k]=json.loads(gzip.decompress(raw))
    all_keys=[]
    def ident(x):
        return tuple(x[k] for k in ("seed","order","seat","strict"))
    for f,off in (("fit",0),("hold",2000)):
        census=inputs[f+".census"]
        expected={(r["seed"]+off+i,i%6,s,b) for i in range(r["boards"]) for s in range(4)
                  for b in (False,True)}
        assert len(census)==len(expected) and {ident(x) for x in census}==expected
        groups=[[x for x in census if x["position"] and x["strict"]==b] for b in (False,True)]
        assert list(map(len,groups))==r["coverage"][f]
        if f not in inputs:
            assert min(map(len,groups))<12 or "fit" not in inputs
            continue
        cap=24 if f=="fit" else 18
        selected=[g[i*len(g)//min(cap,len(g))] for g in groups for i in range(min(cap,len(g)))]
        assert [{k:v for k,v in x.items() if k not in ("keys","outcomes")} for x in inputs[f]]==selected
        for x in inputs[f]:
            assert len(x["keys"])==len(x["outcomes"])==TAPES[f]
            plans=x["position"]["plans"]
            assert len(plans)==2
            assert all([m[0] for m in z]==["road"]*x["position"]["free"]+["settlement"] and z[0]!=z[1]
                       and z[0]!=x["position"]["anchor"] for z in plans)
            for tape in x["outcomes"]:
                assert len(tape)==3 and tape[1][1]==tape[2][1]==1
                assert all(w in (0,1) and b in (0,1) and t>=x["position"]["turn"] for w,b,t in tape)
                if plans[0]==plans[1]:
                    assert tape[1]==tape[2]
            all_keys.extend(x["keys"])
    assert len(set(all_keys))==len(all_keys)
    if "fit" in inputs:
        raw=path.with_suffix(".model.json").read_bytes()
        m=json.loads(raw)
        assert sha256(raw).hexdigest()==r["model_sha256"] and fit(inputs["fit"])==m
        for f in ("fit","hold"):
            if f in inputs:
                assert metrics(inputs[f],m)==r[f]
    print(len(all_keys)*3,"terminal branches; audit passed")


if __name__=="__main__":
    audit(Path(sys.argv[1]))
