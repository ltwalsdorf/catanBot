"""Preserve exact matched tape labels and game rows with stable compression."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import json
from pathlib import Path
from random import Random

def main():
    p=ArgumentParser(description=__doc__)
    for k in ("input","audit","native","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--comparison-audit",type=Path)
    p.add_argument("--comparison-native",type=Path)
    p.add_argument("--stem",default="challenger-127-claim-bank")
    a=p.parse_args()
    r=json.loads(a.input.read_text())
    assert not r["smoke"] and r.get("decision")
    raw=r.pop("labels_raw")
    panels={}
    for k in tuple(r):
        if k.endswith("_boards_raw"):panels[k[:-11]]=r.pop(k)
        if isinstance(r.get(k),dict) and "results" in r[k]:
            rows=r[k].pop("results")
            assert panels.get(k,rows)==rows
            panels[k]=rows
    assert len({(z[0],z[2]) for z in raw})==len(raw)
    result={}
    for label,h in (("train",False),("held",True)):
        x=[z for z in raw if (z[1]%4==0)==h and z[-1]]
        detail={}
        for arm,name in enumerate(("incumbent","exchange")):
            c=Counter()
            for _,_,p0,_,row in x:
                assert len(row[8])==4
                for tape in row[8]:
                    target,funded,own,others,points,win=tape[arm]
                    if target:
                        assert (target[-1]=="claim")== (target[2]==row[1])
                        if target[1]==p0:c["common_claim" if target[-1]=="claim" else "own_adjacent_block"]+=1
                        else:c["rival_claim" if target[-1]=="claim" else "rival_adjacent_block"]+=1
                    c["funded"]+=funded is not None
                    c["own_elsewhere"]+=len(own)
                    c["rival_elsewhere"]+=len(others)
                    c["points"]+=points
            detail[name]=c
        board=defaultdict(list)
        strata=defaultdict(Counter)
        for seed,_,focal,_,row in x:
            for old,new in row[8]:
                def owned(b):
                    y=b[0]
                    return bool(y and y[1]==focal and y[-1]=="claim")
                board[seed].append(int(owned(new))-int(owned(old)))
                for key in (f"anchor:{row[5][0]}",f"rate:{round(2+2*row[7][7])}:1",
                            f"distance:{row[2]}"):
                    strata[key].update(tapes=1,incumbent_claims=owned(old),exchange_claims=owned(new),
                                       points_delta=new[4]-old[4])
        samples=[(sum(x),len(x)) for x in board.values()]
        extra=None
        if samples:
            rng=Random(12765)
            boot=[]
            for _ in range(6000):
                chosen=rng.choices(samples,k=len(samples))
                boot.append(sum(x for x,_ in chosen)/sum(n for _,n in chosen))
            boot.sort()
            extra={"boards":len(samples),"paired_rate_delta":sum(x for x,_ in samples)/sum(n for _,n in samples),
                   "descriptive_cluster_interval":[boot[150],boot[5849]],"reps":6000}
        result[label]={"positions":len(x),"paired_tapes":len(x)*4,"observed":detail,"descriptive_common_claim":extra,"descriptive_strata":strata}
    a.output.mkdir(exist_ok=True)
    s=a.output/a.stem
    p=s.with_suffix(".paired.json.gz")
    data=json.dumps({"labels":raw,"boards":panels},sort_keys=True,separators=(",",":")).encode()
    p.write_bytes(gzip.compress(data,mtime=0))
    r["observed_construction"]=result
    r["data"]={"path":str(p),"bytes":p.stat().st_size,"sha256":sha256(p.read_bytes()).hexdigest(),
        "raw_sha256":sha256(data).hexdigest(),
        "source_columns":["board_seed","offset","focus_seat","strict","observation_or_null"],
        "observation_columns":["turn","common_vertex","focal_roads_remaining","nearest_threat_seat","threat_vertex",
                               "anchor_action","bank_action","public_features","matched_tapes","bank_menu_size"],
        "branch_columns":["first_occupancy_or_block","funded_turn_offset","own_other_builds","rival_other_builds","points_delta","winner"]}
    r["audit"]=json.loads(a.audit.read_text())
    r["native"]=json.loads(a.native.read_text())
    if a.comparison_audit is not None:r["comparison_audit"]=json.loads(a.comparison_audit.read_text())
    if a.comparison_native is not None:r["comparison_native"]=json.loads(a.comparison_native.read_text())
    s.with_suffix(".json").write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
    print(r["data"],result)
if __name__=="__main__":main()
