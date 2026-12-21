"""Learn opening choices from exact nonnested recipe flexibility across two settlements."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

import numpy as np

from planning_snake import BLOCK,board_features,legal_mask,pair_value,proxy_order,read_snake
from simulator import Action,SETUP,COSTS,covers
from board import TOUCHES
from functools import lru_cache
from train_recent_pooled_economic_rank import memory,dice,sampled_future
from train_planning_v2 import save
import train_coverage_first_rank as core
import train_graph_proposal_strata as framework

SEED=50347000
BOARDS=60
CAP=16
FLOOR=12
TAPES=8
MARGIN=.03
KEYS=("seed","order","seat","strict")


def forecast(profiles,mask,owners,seq,style,pivot):
    owned=list(owners)
    picks=[]
    for i,s in enumerate(seq):
        choices=[q for q in proxy_order(profiles,owned[s],style) if mask&(1<<q)]
        if not choices or (pivot==i and len(choices)<2):
            return None,picks
        site=choices[int(pivot==i)]
        picks.append(site)
        mask&=~BLOCK[site]
        if owned[s] is None:
            owned[s]=site
    return mask,picks


def setup_cfg():
    return read_snake(core.core._INCUMBENT["snake"])


@lru_cache(maxsize=16384)
def portfolio(board,q,z):
    hand=[0]*5
    claims=[[0]*5 for _ in range(13)]
    for t in TOUCHES[z]:
        if board.numbers[t]:
            hand[board.resources[t]]+=1
    for a in (q,z):
        for t in TOUCHES[a]:
            if roll:=board.numbers[t]:
                claims[roll][board.resources[t]]+=1
    totals=Counter()
    for roll in range(2,13):
        totals[tuple(claims[roll])]+=6-abs(7-roll)
    return options(totals,tuple(hand))


def options(totals,hand):
    """Alternatives, not joint spending; settlement is not counted on top of road."""
    recipes=[COSTS[k] for k in ("road","buy","city")]
    wide=any_funded=mask_road=mask_buy=mask_city=0
    for x,n in totals.items():
        for y,m in totals.items():
            result=tuple(a+b+c for a,b,c in zip(hand,x,y,strict=True))
            r,b,c=(covers(result,f) for f in recipes)
            w=n*m
            wide+=w*(r+b+c>=2)
            any_funded+=w*bool(r or b or c)
            mask_road+=w*r
            mask_buy+=w*b
            mask_city+=w*c
    return tuple(x/1296 for x in (wide,any_funded,mask_road,mask_buy,mask_city))


def capture(b,v,a):
    seat=v.seat
    owners=[next((q for q,z in enumerate(v.buildings) if z and z[0]==s),None) for s in range(4)]
    n=sum(z is not None for z in v.buildings)
    seq=SETUP[n+1:]
    seq=seq[:seq.index(seat)]
    profiles=board_features(v.board)
    params=setup_cfg()
    mask=legal_mask(v.buildings)
    score={z:b.score(v,z) for z in v.actions}
    choices=list(dict.fromkeys([a,*sorted(v.actions,key=lambda z:(score[z],z.args),reverse=True)[:7]]))
    rows={}
    for c in choices:
        q=c.args[0]
        owners[seat]=q
        pks=[]
        for style in (0,1,2):
            rest,_=forecast(profiles,mask&~BLOCK[q],owners,seq,style,-1)
            if rest is None:
                continue
            option=max(((pair_value(profiles,q,i,params),-i) for i in range(len(BLOCK)) if rest&(1<<i)),default=None)
            if option is None:
                continue
            s,key=option
            z=-key
            pks.append((s,z,portfolio(v.board,q,z)))
        if len(pks)!=3:
            continue
        mean=float(np.mean([x[0] for x in pks]))
        funding=np.mean([x[2] for x in pks],axis=0).tolist()
        rows[c]=[mean,*funding,score[c],[x[1] for x in pks]]
    if a not in rows:
        return None
    old=rows[a]
    opts=[q for q,z in rows.items() if q!=a and z[0]>=old[0]-.45 and z[1]>=old[1]+.035]
    if not opts:
        return None
    c=max(opts,key=lambda q:(rows[q][1],rows[q][0],score[q],q.args))
    z=rows[c]
    x=[1.,seat/3,len(seq)/6,old[0]/8,(z[0]-old[0])/4,(z[6]-old[6])/4]
    p=[old[1],*(y-x for x,y in zip(old[1:6],z[1:6],strict=True))]
    return dict(actions=[list(a.args),list(c.args)],x=x,extra=p,values=[old,z],interim=list(seq))


def keys(fold):
    start=SEED+2000*(fold=="hold")
    return [(start+i,i%6,p,s) for i in range(BOARDS) for p in range(4) for s in (False,True)]


def trace(k):
    s=core.source(*k)
    for _ in range(16):
        b,v=s.decision()
        a=b.choose(v)
        if v.phase=="setup_settlement" and v.seat==k[2]:
            return capture(b,v,a),s
        s.advance(a)
    raise RuntimeError("First settlement not visited")


def census(k):
    p,_=trace(k)
    return dict(zip(KEYS,k,strict=True))|{"position":p}


def select(rows):
    out=[]
    for strict in (False,True):
        q=[r for r in rows if r["strict"]==strict and r["position"]]
        used=set()
        counts=Counter()
        if len({r["seed"] for r in q})<FLOOR:
            return []
        while len(used)<CAP:
            avail=[r for r in q if r["seed"] not in used]
            if not avail:
                break
            r=min(avail,key=lambda z:(counts["seat",z["seat"]]+counts["order",z["order"]],
                                               sha256(f'{z["seed"]}/{z["seat"]}'.encode()).digest()))
            used.add(r["seed"])
            counts["seat",r["seat"]]+=1
            counts["order",r["order"]]+=1
            out.append(r)
    return out


def branch(sim,args,t,seat):
    s=deepcopy(sim,memory(sim))
    g=s.game
    g.dice=dice(t^0x326D59)
    sampled_future(g,t^0x326D3A)
    s.advance(Action("settlement",tuple(args)))
    second=None
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),g.turn,second]
        b,v=s.decision()
        a=b.choose(v)
        if second is None and v.phase=="setup_settlement" and v.seat==seat:
            second=a.args[0]
        s.advance(a)
    raise RuntimeError("Unfinished continuation")


def label(r):
    p,s=trace(tuple(r[k] for k in KEYS))
    if p!=r["position"]:
        raise ValueError("Failed to replay exact opening decision")
    ts=[r["seed"]*4096+r["seat"]*128+int(r["strict"])*64+i for i in range(TAPES)]
    return dict(row=r,tapes=ts,outcomes=[[branch(s,a,t,r["seat"]) for a in p["actions"]] for t in ts])


def vector(r,funding):
    p=r["row"]["position"]
    return p["x"]+(p["extra"] if funding else [])


def fit(rows):
    y=[np.mean([b[0]-a[0] for a,b in r["outcomes"]]) for r in rows]
    m={}
    for key in ("nominal","funding"):
        x=np.asarray([vector(r,key=="funding") for r in rows])
        st=np.maximum(.15,np.sqrt(np.mean(x*x,axis=0)))
        u=x/st
        m[key]=dict(scale=st.tolist(),w=np.linalg.solve(u.T@u+1.5*np.eye(u.shape[1]),u.T@y).tolist())
    return m


def metrics(rows,m):
    out={}
    for strict in (False,True):
        rr=[r for r in rows if r["row"]["strict"]==strict]
        raw={k:np.asarray([vector(r,k=="funding") for r in rr])/z["scale"]@z["w"] for k,z in m.items()}
        picks={k:set(np.flatnonzero(v>=MARGIN)) for k,v in raw.items()}
        picks["equal_nominal"]=set(np.argsort(-raw["nominal"],kind="stable")[:len(picks["funding"])])
        picks.update(natural=set(),alternate=set(range(len(rr))))
        c=Counter()
        for i,r in enumerate(rr):
            c["tapes"]+=len(r["outcomes"])
            c["menus"]+=1
            for k,z in picks.items():
                c[k+"_edits"]+=i in z
                c[k+"_wins"]+=sum(a[i in z][0] for a in r["outcomes"])
        c["diff"]=len(picks["funding"]^picks["equal_nominal"])
        out[str(int(strict))]=dict(c)
    return out


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    p=a.output
    init,pins=framework.setup()
    report=dict(seed=SEED,base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins=pins,job=sha256(Path(__file__).read_bytes()).hexdigest(),files={},coverage={})
    with ProcessPoolExecutor(7,initializer=core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            c=list(pool.map(census,keys(fold),chunksize=2))
            report["files"][fold+"_census"]=core.write_raw(p.with_suffix(f".{fold}-census.json.gz"),c)
            report["coverage"][fold]={str(int(s)):len({r["seed"] for r in c if r["strict"]==s and r["position"]})
                                      for s in (False,True)}
            print(fold,report["coverage"][fold],flush=True)
            sel=select(c)
            if not sel:
                break
            rows=list(pool.map(label,sel))
            report["files"][fold+"_labels"]=core.write_raw(p.with_suffix(f".{fold}-labels.json.gz"),rows)
            if fold=="fit":
                m=fit(rows)
                f=p.with_suffix(".model.json")
                save(f,m)
                report["files"]["model"]=sha256(f.read_bytes()).hexdigest()
            report[fold]=metrics(rows,m)
            print(report[fold],flush=True)
    save(p,report)


if __name__=="__main__":
    main()
