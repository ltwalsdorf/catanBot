"""Fitted, public-information plans for one or more legal endgame dev buys."""
from collections import Counter
from dataclasses import replace
from math import comb,isfinite
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from planning_certified_finish import initial,score,steps,advance
from planning_deck_race import unknown_deck
from planning_trade_defense import active_seat
from resource_tracker import change
from simulator import Action,COSTS,bank_rate,covers
from weighted_bot import build_deficit

FEATURES=("bias","p_close","p_close_x_urgency","p_close_x_behind","buy_count",
          "net_spend","bank_count","city_count","settlement_count","spare_hand",
          "rival_pressure","prebuy_build_cost","own_nine","anchor_end","anchor_buy",
          "anchor_build","anchor_bank","cheap_bank","preserve_city","preserve_settlement")


def chance(n,k,d,need):
    """Exchangeable unseen slots, including hidden opponents' hands."""
    if need<=0:return 1.
    if not 0<=k<=n or not 0<=d<=n or need>min(k,d):return 0.
    return sum(comb(k,i)*comb(n-k,d-i) for i in range(max(need,d-n+k),min(k,d)+1))/comb(n,d)


def candidates(v,used,anchor,max_buys=3,allow_bank=True,limit=150):
    seat=v.seat
    if (v.phase!="main" or v.offer is not None or active_seat(v)!=seat or
        v.scores[seat] not in (8,9) or not v.development_remaining or sum(v.hand)<3 or
        anchor.kind not in ("end","buy","bank","city","settlement","road","offer")):
        return ()
    unknown=unknown_deck(v,used)
    n,k=sum(unknown.values()),unknown.get("point",0)
    if not k or n<v.development_remaining:return ()
    own=v.scores[seat]
    lead=max(v.scores[p] for p in range(4) if p!=seat)
    urgency=max(0.,(lead-6)/3.)
    # Limit both the action depth and the number of projected states.
    # Dropping a branch removes an option, never makes a move legal.
    frontier=[(initial(v),(),0,0,0,0,0)]
    seen=set();found=[];spent=0
    depth=5 if allow_bank else 3
    for i in range(depth):
        nxt=[]
        for node,line,buys,banks,cities,settles,bank_loss in frontier:
            options=v.actions if not line else tuple(steps(node,seat,v.board))
            if line and covers(node.hand,COSTS["buy"]):options=(Action("buy"),*options)
            # Prioritize legal builds and direct buys before exploring bank branches.
            for a in options:
                if a.kind not in ("buy","bank","city","settlement"):continue
                buy=a.kind=="buy";bank=a.kind=="bank";city=a.kind=="city";settle=a.kind=="settlement"
                if buy and (buys>=max_buys or buys>=v.development_remaining):continue
                if bank and (not allow_bank or banks>=2):continue
                if (city or settle) and (not allow_bank or own!=8 or cities+settles or buys):continue
                if bank and line and line[-1].kind=="bank" and line[-1].args==a.args[::-1]:continue
                spent+=1
                if spent>limit and not buy:continue
                if spent>limit+24:break
                if buy:
                    after=replace(node,hand=change(node.hand,give=COSTS["buy"]),bank=change(node.bank,take=COSTS["buy"]))
                    extra=0
                else:
                    after=advance(node,seat,v.board,a)
                    extra=bank_rate(v.board.ports,node.buildings,seat,a.args[0])-1 if bank else 0
                target=10-score(after,seat)
                if target<=0:continue   # a deterministic proof already has priority
                m=buys+buy; new_banks=banks+bank
                nc=cities+city; ns=settles+settle; lost=bank_loss+extra
                path=(*line,a)
                if buy and path!=(anchor,):
                    p=chance(n,k,m,target)
                    if p>0:
                        x=(1.,p,p*urgency,p*max(0,lead-own),m/3,(sum(v.hand)-sum(after.hand))/10,
                           new_banks/2,nc,ns,min(1.,sum(after.hand)/9),urgency,
                           (nc+ns)*max(0,1-p),float(own==9),float(anchor.kind=="end"),
                           float(anchor.kind=="buy"),float(anchor.kind in ("road","city","settlement")),
                           float(anchor.kind=="bank"),(new_banks*3-lost)/4,
                           1/(1+build_deficit(after.hand,COSTS["city"])),1/(1+build_deficit(after.hand,COSTS["settlement"])))
                        found.append((path,x,p))
                key=(after,m,new_banks,nc,ns)
                if key not in seen and m<min(max_buys,v.development_remaining):
                    seen.add(key)
                    nxt.append((after,path,m,new_banks,nc,ns,lost))
        frontier=sorted(nxt,key=lambda z:(-(score(z[0],seat)+z[2]),build_deficit(z[0].hand,COSTS["buy"]),z[3],-sum(z[0].hand)))[:22]
        if not frontier or spent>limit+24:break
    return sorted(found,key=lambda t:(-t[2],len(t[0]),t[1][5]))[:32]


def read_deck_finish(cfg):
    if not isinstance(cfg,dict) or set(cfg)!={"weights","floor","bank","buys"}:raise ValueError("Invalid deck finish fields")
    w,f,b,n=(cfg[k] for k in ("weights","floor","bank","buys"))
    if not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(x) not in (float,int) or not isfinite(x) or abs(x)>20 for x in w):
        raise ValueError("Invalid deck finish weights")
    if type(b) is not bool or type(n) is not int or not 1<=n<=3 or type(f) not in (int,float) or not isfinite(f) or not 0<=f<=.5:
        raise ValueError("Invalid deck finish limits")
    return tuple(w),f,b,n


class DeckFinishBot(WinningOfferBot):
    def __init__(self,*args,offer,deck_finish):
        super().__init__(*args,offer=offer)
        self.weights_finish,self.floor_finish,self.allow_bank,self.buy_limit=deck_finish
        self.used_finish=Counter()
        self.deck_turn=None; self.deck_queue=(); self.deck_attempt=None
        self.last_deck_plan=()

    def observe(self,v):
        super().observe(v)
        for e in v.events:
            if e.kind=="development":self.used_finish[e.data[1]]+=1

    def choose(self,v):
        self.last_deck_plan=()
        last=self.last_offer
        old_queued=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        if old_queued or self.last_certificate or self.last_winning_quote or v.phase!="main" or v.offer is not None:
            self.deck_queue=()
            return a
        if (self.deck_queue and v.turn==self.deck_turn and self.deck_queue[0] in v.actions and
            unknown_deck(v,self.used_finish).get("point",0)>0):
            self.last_offer=last
            n,*tail=self.deck_queue
            self.deck_queue=tuple(tail)
            return n
        self.deck_queue=()
        if self.deck_attempt==v.turn:return a
        options=candidates(v,self.used_finish,a,self.buy_limit,self.allow_bank)
        if not options:return a
        def rank(t):return sum(w*z for w,z in zip(self.weights_finish,t[1])),t[2],-len(t[0])
        best=max(options,key=rank)
        if rank(best)[0]<=self.floor_finish:return a
        line,x,p=best
        self.last_offer=last
        self.deck_attempt=self.deck_turn=v.turn
        self.last_deck_plan=line,x,p
        self.deck_queue=line[1:]
        return line[0]


def policy(seed,seat,cfg):
    if cfg.get("architecture")!="planning-deck-finish-v1":return older(seed,seat,cfg)
    return DeckFinishBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),deck_finish=read_deck_finish(cfg["deck_finish"]))
