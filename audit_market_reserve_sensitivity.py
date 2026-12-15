"""Check whether low activation, rather than weak market signal, changes edit routing."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip,json
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean

from fit_dense_value import CONTROL,PIN
from planning_market_reserve import probability
from train_market_reserve import BAND,FIT,calibrate,collect,init,one_per_turn
from train_planning_v2 import save

OFFSET=9000
N=24


def cuts(forecast,w):
    x=[x for v in forecast.values() for g in v if g["seed"]<BAND+FIT for _,x,ed,_ in g["rows"] if ed]
    # Test saturation independently: fix a median relative activation on
    # the already separated fit sample; do not use previous held outcomes.
    return [sorted(probability(a,y) for y in x)[(len(x)-1)//2] for a in w]


def metrics(rows,w,ts):
    c=Counter();distinct=set();games=set()
    for g in rows:
        for t,x,ed,y in g["rows"]:
            if not ed:continue
            b,f=[probability(z,x)<=k for z,k in zip(w,ts)]
            c["menu"]+=1;c["market_edits"]+=f;c["state_edits"]+=b
            c["market_only"]+=f and not b;c["state_only"]+=b and not f
            if b!=f:
                distinct.add(g["seed"])
                games.add((g["seed"],g["seat"]))
    groups=defaultdict(list)
    data=[]
    for g in rows:
        for x,y in one_per_turn([g]):
            errors=[(probability(z,x)-y)**2 for z in w]
            data.append((y,*errors))
            groups[g["seed"]].append(errors[0]-errors[1])
    ds=[mean(v) for v in groups.values()]
    rng=Random(228)
    d=sorted(mean(rng.choices(ds,k=len(ds))) for _ in range(3000))
    return dict(actions=c,different_boards=len(distinct),different_games=len(games),positive=sum(x[0] for x in data),
        n=len(data),brier=[mean(x[i] for x in data) for i in (1,2)],brier_board_gain=mean(ds),
        board_bootstrap_ci95=[d[75],d[2924]],censored=sum(g.get("censored",False) for g in rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("pages","source","raw","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    src=json.load(gzip.open(a.source,"rt"))["forecast"]
    w,*_=calibrate(src)
    ts=cuts(src,w)
    f=a.pages/"models"/(CONTROL+".json")
    assert sha256(f.read_bytes()).hexdigest()==PIN
    cat={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    raw={}
    with ProcessPoolExecutor(max_workers=7,initializer=init,initargs=(str(a.pages/"runtime"),json.loads(f.read_text()),graph)) as pool:
        for k,q in (("ordinary",False),("conservative",True)):
            raw[k]=list(pool.map(collect,((i,p,q) for i in range(OFFSET,OFFSET+N) for p in range(4)),chunksize=2))
            print(k,metrics(raw[k],w,ts),flush=True)
    with a.raw.open("wb") as f,gzip.GzipFile(fileobj=f,mode="wb",mtime=0,filename="") as z:
        z.write((json.dumps(raw,sort_keys=True,separators=(",",":"))+"\n").encode())
    save(a.output,dict(experiment="228-sensitivity",diagnostic_only=True,seed=BAND+OFFSET,boards=N,
        cutoffs=ts,heads=w,incumbent=CONTROL,incumbent_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),
        design="After the preregistered router's cutoff nearly saturated, test whether two training-only median cuts generate different actions on a separately seeded diagnostic panel. No policy intervenes; exact threshold is not a release candidate. Cast both probabilities to the same fit quantile, measure actual out-of-sample receipt prediction and board-cluster uncertainty.",
        results={k:metrics(v,w,ts) for k,v in raw.items()},
        raw=dict(path=str(a.raw),sha256=sha256(a.raw.read_bytes()).hexdigest())))
if __name__=="__main__":main()
