"""Choose opening road directions using public forecasts through the end of setup."""
from math import isfinite
from board import EDGES, INCIDENT, road_expansion_sites
from planning_snake import BLOCK, board_features, legal_mask
from planning_opening_denial import choose_projected
from planning_road_frontier import reachable
from planning_winning_offer import WinningOfferBot, policy as older, parameters, read_snake, read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer
from simulator import SETUP

ARCH="planning-setup-roads-v1"


def read(c):
    if (not isinstance(c,dict) or set(c)!={"mode","weight","floor","margin"} or
        c["mode"] not in ("static","forecast","competition","second") or
        any(type(c[k]) not in (int,float) or not isfinite(c[k]) or not 0<=c[k]<=4
            for k in ("weight","floor","margin"))):
        raise ValueError("Invalid setup road settings")
    return c["mode"],c["weight"],c["floor"],c["margin"]


def site_value(profiles, site, inventory):
    pips,_,ports=profiles[site]
    return (sum(p*(.70+1.8/(3+h)) for p,h in zip(pips,inventory))+
            1.9*bool(ports)+1.2*sum(bool(p) and h==0 for p,h in zip(pips,inventory)))/12


def supply(p,b,s):
    return [sum(p[i][0][r] for i,q in enumerate(b) if q and q[0]==s) for r in range(5)]


def future(p,v,edge,style,snake):
    b=list(v.buildings);roads=list(v.roads);roads[edge]=v.seat
    mask=legal_mask(b)
    pairs=[[i for i,q in enumerate(b) if q and q[0]==s] for s in range(4)]
    for s in SETUP[sum(map(len,pairs)):]:
        site=choose_projected(p,pairs[s],mask,style,snake,s==v.seat)
        if site is None:return None
        b[site]=(s,1)
        pairs[s].append(site)
        mask&=~BLOCK[site]
        bs,rs=tuple(b),tuple(roads)
        own=supply(p,bs,s)
        def quality(e):
            return max((site_value(p,i,own)/(1+.73*d) for i,d in road_expansion_sites(bs,rs,s,e) if d<=2),default=0.)
        chosen=max((e for e in INCIDENT[site] if roads[e] is None),key=lambda e:(quality(e),-e))
        roads[chosen]=s
    roads[edge]=None
    return tuple(b),tuple(roads)


def opportunity(p,b,r,own,edge,competitive):
    inv=supply(p,b,own)
    old=dict(reachable(b,r,own,2))
    adversary={}
    if competitive:
        for seat in range(4):
            if seat!=own:
                for site,d in reachable(b,r,seat,2):
                    adversary[site]=min(d,adversary.get(site,3))
    vals=[]
    for v,d in road_expansion_sites(b,r,own,edge):
        # Counting production only if this road reaches it faster than an
        # alternative branch avoids rewarding redundant directions.
        if d>2 or old.get(v,3)<=d:continue
        value=site_value(p,v,inv)/(1+.72*d)
        rival=adversary.get(v,3)
        if competitive and rival<=d+1:
            value*=.43 if rival<d else .61 if rival==d else .82
        vals.append(value)
    vals.sort(reverse=True)
    return sum(x*w for x,w in zip(vals,(1.,.24,.09)))


def options(bot,v,base):
    mode,weight,floor,margin=bot.setup_roads
    n=sum(x is not None for x in v.buildings)
    if not weight or not 1<=n<=len(SETUP) or SETUP[n-1]!=v.seat or (mode=="second" and n<=4):
        return ()
    p=board_features(v.board)
    rows=[]
    base_score=bot.score(v,base)
    for action in v.actions:
        if action.kind!="road":continue
        edge=action.args[0]
        score=bot.score(v,action)
        if score<base_score-1.05:continue
        if mode=="static":
            values=[opportunity(p,v.buildings,v.roads,v.seat,edge,False)]
        else:
            values=[]
            for style in (0,1,2) if n<len(SETUP) else (0,):
                view=future(p,v,edge,style,bot.lookahead)
                if view is None:return ()
                values.append(opportunity(p,*view,v.seat,edge,mode in ("competition","second")))
        value=(sum(values)/len(values)+floor*min(values))/(1+floor)
        rows.append((action,score+weight*value,tuple(values)))
    return rows


class SetupRoadBot(WinningOfferBot):
    def __init__(self,*args,setup_roads,**kw):
        super().__init__(*args,**kw)
        self.setup_roads=setup_roads

    def choose(self,v):
        a=super().choose(v)
        self.last_setup_road=()
        if v.phase!="setup_road" or a.kind!="road" or len(v.actions)<2:
            return a
        rows=options(self,v,a)
        if not rows:return a
        base=next(x for x in rows if x[0]==a)
        best=max(rows,key=lambda x:(x[1],x[0]==a))
        if best[0]!=a and best[1]>base[1]+self.setup_roads[-1]:
            self.last_setup_road=(a,best[0],base[2],best[2])
            return best[0]
        return a


def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return SetupRoadBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),read_cards(cfg["cards"]),
        read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),read_premium(cfg["trade_premium"]),
        read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),offer=read_offer(cfg["winning_offer"]),setup_roads=read(cfg["setup_roads"]))
