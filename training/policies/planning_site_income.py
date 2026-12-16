"""Score the timing and usable combinations of production after a legal build."""
from math import isfinite
from functools import lru_cache

from planning_certified_finish import initial
from planning_spend_frontier import apply,draws,horizon,positions
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,read_offer,read_commit,
    parameters,read_cards,read_counter,read_monopoly,read_premium,read_snake,read_defense)
from simulator import COSTS,covers,bank_rate
from weighted_bot import build_deficit
from board import INCIDENT,TOUCHES

FEATURES=("prior","income","port","route","number_ready","late_ready","soon_city",
          "soon_settlement","soon_dev","deficit","no_receipts","bursty",
          "port_quality","next_spot","threat_block","initially_early","city_early","settlement_early")


@lru_cache(maxsize=16384)
def forecast(hist,hand,cities,settlements,dev):
    costs=[COSTS[k] for k,b in (("city",cities),("settlement",settlements),("buy",dev)) if b]
    if not costs:return (0.,)*8
    def distribution(rolls):
        rows=[]
        for receipt,p in horizon(hist,rolls):
            h=tuple(n+k for n,k in zip(hand,receipt))
            gaps=tuple(build_deficit(h,c) for c in costs)
            rows.append((p,tuple(g==0 for g in gaps),min(gaps)))
        return rows
    soon,later=distribution(4),distribution(8)
    direct=lambda a:sum(p*any(y) for p,y,_ in a)
    g=sum(p*z for p,_,z in soon)/5
    each=[]
    j=0
    for b in (cities,settlements,dev):
        each.append(sum(p*f[j] for p,f,_ in soon) if b else 0.)
        j+=int(b)
    probability_blank=(sum(w for h,w in hist if not any(h))/36.)**4
    burst=sum(w*max(0,sum(h)-1)**2 for h,w in hist)/36.
    single=sum(w*(sum(h)==1) for h,w in hist)/36.
    return (direct(soon),direct(later),*each,g,probability_blank,burst+.3*single)


def menu(bot,v,a):
    if (a.kind not in ("settlement","city") or v.phase!="main" or v.offer is not None
        or active_seat(v)!=v.seat or not 3<=v.scores[v.seat]<=8):
        return ()
    short=[x for x in v.actions if x.kind==a.kind and x!=a]
    if not short:return ()
    seat=v.seat;root=(initial(v),0)
    early=max(0.,1-v.turn/100.)
    ref=bot.score(v,a)
    def model(b,prior):
        state,_=apply(root,v,b)
        asset=b.args[0]
        prod,port,goals,route=positions(v.board,state.buildings,state.roads,seat,v.robber)
        names={k for k,_ in goals}
        hist=draws(v.board,state.buildings,state.bank,seat,v.robber)
        f=forecast(hist,state.hand,"city" in names,"settlement" in names,bool(v.development_remaining))
        rate=tuple(bank_rate(v.board.ports,state.buildings,seat,r) for r in range(5))
        port_supply=sum(w*sum(h[i]*(4-rate[i])/4. for i in range(5)) for h,w in hist)/36.
        threat=any(sum(v.roads[e]==p for e in INCIDENT[asset])>=2
                   for p in range(4) if p!=seat) if b.kind=="settlement" else False
        c=float(b.kind=="city")
        x=(prior/9.,prod,port_supply,route,*f,port,route*(1-c),float(threat),
                     f[0]*early,prod*early*c,prod*early*(1-c))
        proxy=.50*prior+4.4*f[0]+1.8*f[1]+prod-f[5]+.38*port_supply+.32*threat
        return x,proxy
    x0,base=model(a,ref)
    rows=[]
    for b in short:
        value=bot.score(v,b)
        if value<ref-3.5:continue
        x,y=model(b,value)
        rows.append((b,tuple(z-w for z,w in zip(x,x0)),y,base))
    return tuple(sorted(rows,key=lambda r:(-r[2],r[0].args))[:4])


def configure(d):
    if not isinstance(d,dict) or set(d)!={"early_weights","win_weights","mix","floor","stage"}:
        raise ValueError("Invalid site-income configuration")
    for k in ("early_weights","win_weights"):
        w=d[k]
        if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(x) not in (int,float) or not isfinite(x) or abs(x)>12 for x in w):
            raise ValueError("Invalid site-income weights")
    for k in ("mix","floor"):
        x=d[k]
        if type(x) not in (int,float) or not isfinite(x) or not 0<=x<=1:raise ValueError("Invalid mix or floor")
    if d["stage"] not in ("all","settlement","proxy"):raise ValueError("Invalid action scope")
    return d


class SiteIncomeBot(WinningOfferBot):
    def __init__(self,*args,offer,site_income):
        super().__init__(*args,offer=offer)
        self.site_income=site_income
        self.last_site_income=()

    def choose(self,v):
        self.last_site_income=()
        protected=bool(self.cert_queue and self.cert_turn==v.turn and
                       self.cert_queue[0] in v.actions and v.offer is None)
        a=super().choose(v)
        if protected or self.last_certificate or self.last_winning_quote:return a
        p=self.site_income
        if p["stage"]=="settlement" and a.kind!="settlement":return a
        ranked=[]
        for b,x,y,prior in menu(self,v,a):
            ev=sum(w*z for w,z in zip(p["early_weights"],x))
            win=sum(w*z for w,z in zip(p["win_weights"],x))
            edge=(y-prior)*.045 if p["stage"]=="proxy" else p["mix"]*ev+(1-p["mix"])*win
            ranked.append((edge,y,b))
        if not ranked:return a
        edge,_,b=max(ranked,key=lambda item:(item[0],item[1],item[2].args))
        if edge<=p["floor"]:return a
        self.last_site_income=(a,b,edge)
        return b


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-site-income-v1":return older(seed,seat,cfg)
    return SiteIncomeBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),site_income=configure(cfg["site_income"]))
