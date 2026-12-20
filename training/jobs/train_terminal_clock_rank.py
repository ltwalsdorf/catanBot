"""Compare binary win labels to time-shaped matched terminal labels."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

from simulator import Action
from train_expert_disagreement import fit,locked,predict
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_same_state_trader_rank as source
import train_graph_proposal_strata as fw

core=fw.ref.core
KEYS=fw.KEYS
SEED=46147000
BOARDS=48
QUOTA={"fit":16,"hold":12}
TAPES={"fit":8,"hold":12}
MARGIN=.04


def labels(job):
    r,n=job
    p=r["position"]
    s=core.source(*(r[k] for k in KEYS))
    for i in range(p["step"]+1):
        bot,v=s.decision()
        before=locked(bot)
        a=bot.choose(v)
        if i!=p["step"]:
            s.advance(a)
    if v.seat!=r["seat"] or before or locked(bot) or source.capture(bot,v,a,i)!=p:
        raise ValueError("Wrong natural prefix")
    opts=[Action(k,tuple(z)) for k,z in p["actions"]]
    k=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(k*16,k*16+n))
    outcomes=[[branch(s,m,x,r["seat"]) for m in opts] for x in tapes]
    return dict(r,position=dict(p,tapes=tapes,rollouts=outcomes))


def utility(win,end,start):
    # The maximum shaping change is 0.2; even the latest win is valued above a loss.
    if end<start:
        raise ValueError("Terminal turn before branch")
    return win+.20*(2*win-1)/(1+(end-start)/16)


def fit_heads(data):
    shaped=[]
    for r in data:
        p=r["position"]
        z=[[[utility(w,end,p["turn"]),end] for w,end in tape] for tape in p["rollouts"]]
        shaped.append({"position":dict(p,rollouts=z)})
    return dict(win=fit(data),clock=fit(shaped))


def metrics(data,heads):
    result={}
    for strict in (False,True):
        p=[r["position"] for r in data if r["strict"]==strict]
        win=[predict(heads["win"],x["x"]) for x in p]
        use={i for i,x in enumerate(p) if predict(heads["clock"],x["x"])>=MARGIN}
        matched=set(sorted(range(len(p)),key=lambda i:(-win[i],i))[:len(use)])
        c=Counter()
        for i,x in enumerate(p):
            pick=dict(anchor=False,always=True,win=win[i]>=MARGIN,clock=i in use,matched=i in matched)
            c["menus"]+=1
            for k,b in pick.items():
                c[k+"_edits"]+=int(b)
            for j,y in enumerate(x["rollouts"]):
                c["pairs"]+=1
                for k,b in pick.items():
                    w,end=y[int(b)]
                    c[k]+=w
                    c[k+"_utility"]+=utility(w,end,x["turn"])
                c["clock_"+("first" if j<len(x["rollouts"])//2 else "second")]+=y[int(pick["clock"])][0]-y[0][0]
        result[str(int(strict))]=dict(c)
    return result


def gate(m):
    return all(c["clock_edits"]>=4 and c["clock"]>=max(c[k] for k in ("anchor","always","win","matched"))+2
               and min(c["clock_first"],c["clock_second"])>=0 for c in m.values())


def configure():
    fw.SEED=SEED
    fw.BOARDS=BOARDS
    fw.BUCKETS=("economic",)
    fw.QUOTA=QUOTA


def setup():
    init,pins=fw.setup()
    pins["framework"]=pins.pop("job")
    pins["job"]=sha256(Path(__file__).read_bytes()).hexdigest()
    pins["source"]=sha256(Path(source.__file__).read_bytes()).hexdigest()
    return init,pins


def main():
    configure()
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    p=a.output
    p.parent.mkdir(parents=True,exist_ok=True)
    init,pins=setup()
    out=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=SEED,boards=BOARDS,
             quota=QUOTA,tapes=TAPES,files={},coverage={},pins=pins,gate=False)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=init) as pool:
        for k in ("fit","hold"):
            rows=list(pool.map(source.census,fw.jobs(k),chunksize=3))
            out["coverage"][k]=fw.coverage(rows)
            out["files"][k+"_census"]=core.write_raw(p.with_suffix(f".{k}-census.json.gz"),rows)
            chosen=fw.select(rows,k)
            print(k,out["coverage"][k],len(chosen),flush=True)
            if not chosen:
                out["decision"]="Insufficient independent menus"
                break
            data=list(pool.map(labels,((r,TAPES[k]) for r in chosen)))
            out["files"][k+"_labels"]=core.write_raw(p.with_suffix(f".{k}-labels.json.gz"),data)
            if k=="fit":
                model=fit_heads(data)
                m=p.with_suffix(".model.json")
                save(m,model)
                out["files"]["model"]=sha256(m.read_bytes()).hexdigest()
            out[k]=metrics(data,model)
            print(k,out[k],flush=True)
            if k=="hold":
                out["gate"]=gate(out[k])
                out["decision"]="Queue 1,008-game prospective comparison" if out["gate"] else "No advancement from paired diagnostic"
    save(p,out)


if __name__=="__main__":
    main()
