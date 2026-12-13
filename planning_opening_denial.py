"""Choose a strong opening while denying stronger rival settlement pairs."""
from functools import lru_cache
from math import isfinite
from board import NEIGHBORS,TOUCHES
from planning_cards import read_cards
from planning_counteroffer import read_counter
from planning_monopoly import read_monopoly
from planning_snake import (BLOCK,board_features,legal_mask,pair_value,proxy_order,read_snake)
from planning_trade_defense import DefenseBot,policy as older,read_defense
from planning_trade_premium import read_premium
from planning_v2 import parameters
from simulator import SETUP,bundle

FEATURES=("own_pair","own_low","own_cards","own_city","own_route",
          "rival_best","rival_average","rival_best_city","rival_best_route","rival_cards",
          "own_relative","rival_before_next","first_relative","second_relative","concentrated_rival")
RADIUS2=tuple(tuple(sorted({o for v in ns for o in NEIGHBORS[v] if o!=i}))
              for i,ns in enumerate(NEIGHBORS))


def launch_cards(board,site):
    return bundle([board.resources[t] for t in TOUCHES[site] if board.resources[t] is not None])


def picked_sites(buildings):
    # Completed rival portfolios are order invariant; unknown historic pair order
    # is never used to derive a launch hand.
    return tuple(tuple(v for v,b in enumerate(buildings) if b and b[0]==s) for s in range(4))


@lru_cache(maxsize=128)
def masks_list(mask):
    return tuple(v for v in range(len(BLOCK)) if mask&(1<<v))


def choose_projected(p,slots,mask,style,snake,own):
    if not slots:
        return next((v for v in proxy_order(p,None,style) if mask&(1<<v)),None)
    f=slots[0]
    sites=masks_list(mask)
    return max(sites,key=lambda v:pair_value(p,f,v,snake) if own else
               pair_value(p,f,v,snake)+(.19*(p[v][0][4]+p[v][0][3]) if style==1 else
                                      .18*(p[v][0][0]+p[v][0][1]) if style==2 else 0.),
               default=None)


def project_draft(board,buildings,focal,vertex,style,snake):
    pairs=[list(x) for x in picked_sites(buildings)]
    n=sum(map(len,pairs))
    if n>=len(SETUP) or SETUP[n]!=focal or not legal_mask(buildings)&(1<<vertex):
        raise ValueError("Invalid setup forecast")
    p=board_features(board)
    mask=legal_mask(buildings)&~BLOCK[vertex]
    launches=[None]*4
    pairs[focal].append(vertex)
    if len(pairs[focal])==2:launches[focal]=launch_cards(board,vertex)
    steps=[(focal,vertex)]
    for seat in SETUP[n+1:]:
        v=choose_projected(p,pairs[seat],mask,style,snake,seat==focal)
        if v is None:return None
        mask&=~BLOCK[v]
        pairs[seat].append(v)
        steps.append((seat,v))
        if len(pairs[seat])==2:
            launches[seat]=launch_cards(board,v)
    return tuple(map(tuple,pairs)),tuple(launches),mask,tuple(steps)


def stats(board,p,pair,hand,mask,snake,focal):
    x,y=pair
    # pair_value uses the second site for an asymmetrical launch heuristic.
    # Average both orders for the long-run quantity; real launch is separate.
    q=.5*(pair_value(p,x,y,snake)+pair_value(p,y,x,snake))
    r=tuple(a+b for a,b in zip(p[x][0],p[y][0]))
    city=min(r[3]/2.,r[4]/3.)+.18*min(r[2],r[3],r[4])
    reach=max((sum(p[i][0]) for i in set(RADIUS2[x])|set(RADIUS2[y]) if mask&(1<<i)),default=0)/12.
    road=.25*min(r[0],r[1])
    launch=0. if hand is None else (.19*sum(hand)+.42*bool(hand[0] and hand[1])+.20*bool(hand[4] and hand[3]))
    dups=max((a+b for i,(a,b) in enumerate(zip(p[x][1],p[y][1])) if i),default=0.)
    return q,city,reach+road,launch,dups


def forecast(bot,v,vertex):
    p=board_features(v.board)
    n=sum(b is not None for b in v.buildings)
    records=[]
    for style in (0,1,2):
        future=project_draft(v.board,v.buildings,v.seat,vertex,style,bot.lookahead)
        if future is None:return None
        pairs,hands,mask,path=future
        x=[stats(v.board,p,pairs[s],hands[s],mask,bot.lookahead,s==v.seat) for s in range(4)]
        own=x[v.seat]
        opponents=[x[s] for s in range(4) if s!=v.seat]
        top=max(z[0] for z in opponents)
        active_rivals={seat for seat,_ in path[1:] if seat!=v.seat}
        next_pressure=max((x[s][0] for s in active_rivals),default=0.)
        records.append((own[0],own[0],own[3],own[1],own[2],top,
                        sum(z[0] for z in opponents)/3,max(z[1] for z in opponents),
                        max(z[2] for z in opponents),sum(z[3] for z in opponents)/3.,
                        own[0]-top,next_pressure,(own[0]-top) if n<4 else 0.,
                        (own[0]-top) if n>=4 else 0.,max(z[4] for z in opponents)))
    return tuple(min(x) if i==1 else sum(x)/3. for i,x in enumerate(zip(*records)))


def options(bot,v,base):
    if v.phase!="setup_settlement" or base.kind!="settlement":
        return []
    n=sum(b is not None for b in v.buildings)
    if n>=len(SETUP) or SETUP[n]!=v.seat or all(s==v.seat for s in SETUP[n+1:]):
        return []
    a=forecast(bot,v,base.args[0])
    if a is None:return []
    base_score=bot.score(v,base)
    pool=sorted(((bot.score(v,b),b) for b in v.actions if b.kind=="settlement" and b!=base),
                key=lambda z:-z[0])[:9]
    out=[]
    for score,b in pool:
        if base_score-score>.95:
            continue
        q=forecast(bot,v,b.args[0])
        if q is None or q[0]<a[0]-.48 or q[1]<a[1]-.63:
            continue
        denial=(a[5]-q[5])+1.0*(a[6]-q[6])+.7*(a[11]-q[11])
        # Denial must concern a rival with an outstanding placement, not only site score.
        if denial<=.045:
            continue
        out.append((b,tuple(y-x for x,y in zip(a,q)),denial))
    return out


def read_denial(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"weights","floor"}:
        raise ValueError("Invalid opening-denial checkpoint")
    w,f=cfg["weights"],cfg["floor"]
    if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(z) not in (int,float) or not isfinite(z) or abs(z)>10 for z in w):
        raise ValueError("Invalid opening-denial weights")
    if type(f) not in (int,float) or not isfinite(f) or not 0<=f<=1:
        raise ValueError("Invalid opening-denial floor")
    return tuple(w),f


class OpeningDenialBot(DefenseBot):
    def __init__(self,seed,seat,base,snake,cards,trade,mono,premium,defense,denial):
        super().__init__(seed,seat,base,snake,cards,trade,mono,premium,defense)
        self.denial_weights,self.denial_floor=denial

    def choose(self,v):
        base=super().choose(v)
        values=options(self,v,base)
        scored=((sum(w*t for w,t in zip(self.denial_weights,row)),hint,a) for a,row,hint in values)
        best=max(scored,key=lambda t:t[:2],default=None)
        return best[2] if best and best[0]>self.denial_floor else base


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-opening-denial-v1":
        return older(seed,seat,cfg)
    return OpeningDenialBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
                            read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),
                            read_monopoly(cfg["monopoly"]),read_premium(cfg["trade_premium"]),
                            read_defense(cfg["trade_defense"]),read_denial(cfg["opening_denial"]))
