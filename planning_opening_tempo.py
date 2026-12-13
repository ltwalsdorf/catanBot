"""Choose between genuinely close opening drafts using fitted early-position value."""
from math import isfinite
from board import NEIGHBORS
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from planning_snake import BLOCK,board_features,legal_mask,pair_value,project
from simulator import SETUP

INPUTS=("legacy_total","legacy_vertex","forecast_value","wood","brick","wool","wheat","ore",
        "road_readiness","city_readiness","dev_readiness","variety","dice_diversity","concentration",
        "port_capacity","starting_types","start_road","future_sites","future_best","future_diversity",
        "stock_wheat_ore","competing_neighbor","nearby_pips")
FEATURES=INPUTS+tuple("second_"+key for key in INPUTS)


def basics(v,profiles,first,second,mask):
    r,a,pa=profiles[first];q,b,pb=profiles[second]
    total=tuple(x+y for x,y in zip(r,q))
    n=tuple(x+y for x,y in zip(a,b))
    road=min(total[0],total[1])/8
    city=min(total[3]/2,total[4]/3)/4
    dev=min(total[2:])/8
    ports=max((sum(total)/30 if k is None else total[k]/9 for k in (*pa,*pb)),default=0)
    near={j for s in (first,second) for m in NEIGHBORS[s] for j in NEIGHBORS[m] if mask&(1<<j) and j not in (first,second)}
    future=[profiles[j][0] for j in near]
    contested=sum(bool(v.buildings[j] and v.buildings[j][0]!=v.seat) for s in (first,second)
                  for m in NEIGHBORS[s] for j in NEIGHBORS[m])
    return (*(t/12 for t in total),road,city,dev,sum(t>0 for t in total)/5,
            sum(t>0 for t in n)/6,sum(max(0,t-1)*(6-abs(7-i)) for i,t in enumerate(n) if t and i)/20,
            ports,sum(t>0 for t in q)/3,float(q[0]>0 and q[1]>0),
            min(1.,len(future)/8),max((sum(p) for p in future),default=0)/14,
            sum(any(p[r]>0 for p in future) for r in range(5))/5,
            (int(q[3]>0)+int(q[4]>0))/2,min(1.,contested/6),(sum(r)+sum(q))/28)


def opening(bot,v,anchor):
    """Reconstruct the shipped opening heuristic without advancing any RNG."""
    if v.phase!="setup_settlement" or anchor.kind!="settlement" or anchor not in v.actions:return {}
    p=bot.lookahead
    seat=v.seat
    n=sum(b is not None for b in v.buildings)
    if not p.forecast or n>=len(SETUP) or SETUP[n]!=seat:return {}
    profiles=board_features(v.board)
    owners=[next((k for k,b in enumerate(v.buildings) if b and b[0]==s),None) for s in range(4)]
    first=owners[seat]
    base={a:bot.score(v,a) for a in v.actions if a.kind=="settlement"}
    shortlist=list(base) if first is not None else sorted(base,key=base.get,reverse=True)[:14]
    if anchor not in shortlist:shortlist.append(anchor)
    mask=legal_mask(v.buildings)
    rest=SETUP[n+1:]
    between=rest[:rest.index(seat)] if first is None else ()
    out={}
    for a in shortlist:
        k=a.args[0]
        if first is not None:
            forecast=pair_value(profiles,first,k,p)
            vals=basics(v,profiles,first,k,mask&~BLOCK[k])
        else:
            owners[seat]=k;vals=[];scores=[]
            for style in ((0,1,2) if between else (0,)):
                still,_=project(profiles,mask&~BLOCK[k],owners,between,style)
                ideas=[(pair_value(profiles,k,j,p),j) for j in range(len(BLOCK)) if still&(1<<j)]
                if ideas:
                    t,j=max(ideas,key=lambda z:z[0])
                    scores.append(t);vals.append(basics(v,profiles,k,j,still&~BLOCK[j]))
                else:
                    scores.append(0.);vals.append((0.,)*(len(INPUTS)-3))
            forecast=(sum(scores)/len(scores)+p.floor*min(scores))/(1+p.floor)
            vals=tuple(sum(z)/len(z) for z in zip(*vals))
        score=base[a]+p.forecast*forecast
        f=(score/18,base[a]/18,forecast/15,*vals)
        out[a]=(score,f+tuple(t*(first is not None) for t in f))
    return out


def options(bot,v,anchor,limit=.44):
    moves=opening(bot,v,anchor)
    if anchor not in moves:return ()
    here,root=moves[anchor]
    rows=[]
    for a,(score,x) in moves.items():
        gap=score-here
        if a!=anchor and gap>=-limit:
            rows.append((a,tuple(u-w for u,w in zip(x,root)),gap))
    return tuple(sorted(rows,key=lambda t:-t[2])[:5])


def read_tempo(c):
    if not isinstance(c,dict) or set(c)!={"early_weights","win_weights","mix","floor","close","stage"}:
        raise ValueError("Invalid opening tempo fields")
    def vector(key):
        w=c[key]
        if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(x) not in (float,int) or not isfinite(x) or abs(x)>25 for x in w):
            raise ValueError("Invalid opening tempo coefficients")
        return tuple(w)
    m,f,h,s=(c[k] for k in ("mix","floor","close","stage"))
    if any(type(x) not in (float,int) or not isfinite(x) for x in (m,f,h)) or not 0<=m<=1 or not 0<=f<=.5 or not .12<=h<=.7 or s not in ("both","first","second"):
        raise ValueError("Invalid opening tempo limits")
    return vector("early_weights"),vector("win_weights"),m,f,h,s


class OpeningTempoBot(WinningOfferBot):
    def __init__(self,*args,offer,opening_tempo):
        super().__init__(*args,offer=offer)
        self.early_w,self.win_w,self.mix,self.floor_tempo,self.close_tempo,self.stage_tempo=opening_tempo

    def choose(self,v):
        self.last_tempo_override=()
        a=super().choose(v)
        if v.phase!="setup_settlement":return a
        stage="second" if any(p and p[0]==v.seat for p in v.buildings) else "first"
        if self.stage_tempo not in (stage,"both"):return a
        rows=options(self,v,a,self.close_tempo)
        if not rows:return a
        w=tuple(self.mix*x+(1-self.mix)*y for x,y in zip(self.early_w,self.win_w))
        ranked=sorted(((sum(u*t for u,t in zip(w,x)),gap,b) for b,x,gap in rows),key=lambda z:z[:2],reverse=True)
        score,gap,b=ranked[0]
        if score<=self.floor_tempo:return a
        self.last_tempo_override=(a,b,score,gap)
        return b


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-opening-tempo-v1":return older(seed,seat,cfg)
    return OpeningTempoBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),opening_tempo=read_tempo(cfg["opening_tempo"]))
