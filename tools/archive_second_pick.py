"""Publish exact matched terminal labels and whole-game validation rows."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import gzip
import json
from pathlib import Path
from random import Random

def main():
    p=ArgumentParser(description=__doc__)
    for k in ("input","audit","native","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    r=json.loads(a.input.read_text())
    assert r.get("decision") and not r["smoke"]
    data=r.pop("labels_raw")
    panels={}
    for k in tuple(r):
        if k.endswith("_boards_raw"):panels[k[:-11]]=r.pop(k)
        if isinstance(r.get(k),dict) and "results" in r[k]:
            x=r[k].pop("results")
            assert panels.get(k,x)==x
            panels[k]=x
    labels={}
    for held in (False,True):
        by_board=defaultdict(lambda:[0,0,0,0])
        for seed,idx,p,strict,o in data:
            if (idx%5==0)!=held or o is None:continue
            assert o[1]!=o[2] and len(o[4])==3
            for x,y in o[4]:
                z=by_board[seed];z[0]+=x[0]==p;z[1]+=y[0]==p;z[2]+=1;z[3]+=y[4]-x[4]
        rows=list(by_board.values())
        rng=Random(131197)
        dist=[]
        for _ in range(6000):
            if rows:
                b=rng.choices(rows,k=len(rows));dist.append(sum(z[1]-z[0] for z in b)/sum(z[2] for z in b))
        dist.sort()
        labels["held" if held else "train"]={"boards":len(rows),"incumbent_wins":sum(z[0] for z in rows),
          "alternative_wins":sum(z[1] for z in rows),"matched_tapes":sum(z[2] for z in rows),
          "early_points_delta":sum(z[3] for z in rows),
          "description":"one alternate per position; not whole-policy performance",
          "descriptive_cluster_range":[dist[150],dist[5849]] if dist else None}
    a.output.mkdir(exist_ok=True)
    s=a.output/"challenger-131-second-pick"
    raw=json.dumps({"labels":data,"panels":panels},separators=(",",":"),sort_keys=True).encode()
    p=s.with_suffix(".paired.json.gz")
    p.write_bytes(gzip.compress(raw,mtime=0))
    r["descriptive"]=labels
    r["data"]={"path":str(p),"sha256":sha256(p.read_bytes()).hexdigest(),"raw_sha256":sha256(raw).hexdigest(),
               "source_columns":["board_seed","offset","focal","strict","observation_or_null"],
               "observation_columns":["existing_vertex","anchor_vertex","alternative_vertex","public_features","paired_tapes","menu_size"],
               "branch_columns":["winner","focal_final_points","max_rival_final_points","terminal_turn",
                                 "focal_early_points","focal_early_building_levels","focal_early_roads"]}
    r["audit"]=json.loads(a.audit.read_text())
    r["native"]=json.loads(a.native.read_text())
    s.with_suffix(".json").write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
    print(r["data"],labels)

if __name__=="__main__":main()
