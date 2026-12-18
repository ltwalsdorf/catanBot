"""Verify fresh cohorts, frozen fit, and three-way continuation labels."""
import sys
from pathlib import Path
from hashlib import sha256
import gzip
import json
import train_quote_three_way_rank as job
from train_planning_v2 import save


def audit(path):
    report=json.loads(path.read_bytes())
    model=json.loads(path.with_suffix(".model.json").read_bytes())
    seen=set()
    menus=0
    job.prev.CAP.update(job.CAP)
    for fold,offset in (("fit",0),("hold",2000)):
        def raw(suffix,key):
            b=path.with_suffix(suffix).read_bytes()
            assert sha256(b).hexdigest()==report["hashes"][key]
            return json.loads(gzip.decompress(b))
        census=raw(f".{fold}.census.json.gz",fold+"_census")
        rows=raw(f".{fold}.json.gz",fold)
        assert {(r["seed"],r["order"],r["seat"],r["strict"]) for r in census}=={
            (job.SEED+offset+i,i%6,s,t) for i in range(48) for s in range(4) for t in (False,True)}
        for (_,d,r),s in zip(job.prev.select(census,fold),rows,strict=True):
            assert d==s["direction"] and r["menus"][d]==s["menu"]
            assert all(s[k]==r[k] for k in ("seed","order","seat","strict"))
            assert len(s["keys"])==len(s["triples"])==job.TAPES[fold]
            assert all(0<=p<=1+1e-12 for p in s["menu"]["p"])
            for k,t in zip(s["keys"],s["triples"],strict=True):
                assert k not in seen and len(t)==3 and t[2][1:3]==[0,0]
                seen.add(k)
                assert all(all(x in (0,1) for x in a[:4]) and a[4]>=s["menu"]["turn"] for a in t)
            menus+=1
        if fold=="fit":
            assert job.fit(rows)==model
        assert job.prev.serial(job.summarize(rows,model))==report["results"][fold]
    return dict(verified=True,menus=menus,paired_tapes=len(seen),continuations=3*len(seen))


if __name__=="__main__":
    p=Path(sys.argv[1])
    a=audit(p)
    save(p.with_name("audit.json"),a)
    print(a)
