"""Archive the unlabelled coverage and exact paired city-purchase branches."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
import gzip,json

ARMS=("reference","reserve")


def summarize(rows,held):
    count=Counter()
    strata=defaultdict(Counter)
    board=defaultdict(lambda:[0,0])
    for seed,i,p,strict,pos in rows:
        if (i%5==0)!=held:continue
        count["sources"]+=1
        if pos is None:continue
        count["contexts"]+=1
        t,hand,f,tapes=pos
        assert len(tapes)==2 and len(f)==18
        diffs=[]
        for a,b in tapes:
            d=int(b[0]==p)-int(a[0]==p);diffs.append(d)
            for cohort in ("all","strict" if strict else "mixed",
                           "high_forecast_delta" if f[1]>=.12 else "low_forecast_delta"):
                c=strata[cohort]
                if d>0:c["focal_gain"]+=1
                elif d<0:c["focal_loss"]+=1
                elif a[0]!=b[0]:c["rival_swap"]+=1
                for key,x in zip(ARMS,(a,b)):
                    c[key+"_wins"]+=x[0]==p
                    c[key+"_games"]+=1
                    c[key+"_city"]+=x[4] is not None
                    c[key+"_city_ready"]+=x[5] is not None
                    c[key+"_points"]+=x[6]
                    c[key+"_buy_count"]+=x[7]
        board[seed][0]+=sum(diffs);board[seed][1]+=2
        count["both_gain"]+=diffs==[1,1]
        count["both_loss"]+=diffs==[-1,-1]
        count["opposite"]+=sum(diffs)==0 and any(diffs)
    rng=Random(135289);data=tuple(board.values());dist=[]
    for _ in range(6000 if data else 0):
        sample=rng.choices(data,k=len(data))
        dist.append(sum(x[0] for x in sample)/sum(x[1] for x in sample))
    dist.sort()
    return {**count,"boards":len(data),"cohorts":dict(strata),
            "paired_descriptive_range":[dist[150],dist[5849]] if dist else None}


def main():
    p=ArgumentParser(description=__doc__)
    for n in ("input","audit","native","output"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args()
    r=json.loads(a.input.read_text());assert r["decision"] and not r["smoke"]
    rows=r.pop("labels_raw")
    assert len(rows)==len({(x[0],x[2]) for x in rows})==r["fit_counts"]["sources"]
    cov=r.pop("coverage_raw");panels={}
    for k in tuple(r):
        if k.endswith("_boards_raw"):panels[k[:-11]]=r.pop(k)
        if isinstance(r.get(k),dict) and "results" in r[k]:
            x=r[k].pop("results")
            assert panels.get(k,x)==x
            panels[k]=x
    r["descriptive"]={("held" if b else "fit"):summarize(rows,b) for b in (False,True)}
    raw=json.dumps({"labels":rows,"coverage":cov,"panels":panels},sort_keys=True,separators=(",",":")).encode()
    base=a.output/"challenger-135-city-liquidity"
    dest=base.with_suffix(".paired.json.gz")
    dest.write_bytes(gzip.compress(raw,mtime=0))
    r["data"]={"path":str(dest),"sha256":sha256(dest.read_bytes()).hexdigest(),"raw_sha256":sha256(raw).hexdigest(),
        "source":["board_seed","offset","focal","strict","observation_or_null"],
        "coverage":["board_seed","offset","focal","strict","unlabelled_opportunity_count"],
        "observation":["turn","hand","features","two_matched_tape_pairs_reference_then_reserve"],
        "branch":["winner","focal_final_points","max_rival_final_points","terminal_turn","first_actual_city_offset_or_null",
                  "first_funded_city_offset_or_null","early_points","dev_buys_through_eight_turns"],
        "interpretation":"One intervention, reference purchase vs immediate legal end. Fixed-board forecast scores only four rolls without a seven. The labels use actual bank and board changes, trades, sevens and dice matching, not the static forecast."}
    r["audit"]=json.loads(a.audit.read_text());r["native"]=json.loads(a.native.read_text())
    base.with_suffix(".json").write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
    print(r["data"],r["descriptive"])

if __name__=="__main__":
    main()
