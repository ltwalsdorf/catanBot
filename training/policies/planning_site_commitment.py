"""Learn when to claim a contested settlement now instead of delaying it."""
from math import isfinite
from board import TOUCHES
from planning_settlement_race import accessible_rivals,claim_probability
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)
from simulator import COSTS,longest_road

ARCH="planning-site-commitment-v1"
DEFER=("buy","bank","road","end")
WIDTH=20

def options(bot,v,a,queued):
    if (queued or bot.last_certificate or bot.last_winning_quote or v.phase!="main" or v.offer
            or a.kind not in DEFER or max(v.scores)>=9 or v.scores[v.seat]>=8):return []
    legal=[b for b in v.actions if b.kind=="settlement"]
    if not legal:return []
    lengths=tuple(longest_road(v.buildings,v.roads,p) for p in range(4)) if a.kind=="road" else None
    prior=bot.score(v,a,lengths)
    if prior>=100:return []
    rows=[]
    cache={}
    for b in legal:
        i=b.args[0];potential=bot.score(v,b)
        if potential>=100 or potential<prior-6:continue
        rivals=accessible_rivals(v,i)
        if not rivals:continue
        for p in rivals:
            if p not in cache:cache[p]=claim_probability(bot,v,p)
        bids=[(cache[p],p,len(sites),i in sites) for p,sites in rivals.items()]
        q,p,count,same=max(bids)
        port=any(i in (j,k) for j,k,_ in v.board.ports)
        pips=sum(6-abs(7-v.board.numbers[j]) for j in TOUCHES[i] if v.board.numbers[j])
        own_nums={v.board.numbers[h] for j,y in enumerate(v.buildings) if y and y[0]==v.seat
                  for h in TOUCHES[j] if v.board.numbers[h]}
        novelty=sum(6-abs(7-v.board.numbers[j]) for j in TOUCHES[i] if v.board.numbers[j] and
                    v.board.numbers[j] not in own_nums)
        x=(1.,(potential-prior)/6.,q,min(1.,sum(z[0] for z in bids)),float(same),
           (4-(p-v.seat)%4)/3.,v.scores[p]/9,v.scores[v.seat]/9,min(1.,len(legal)/4),
           pips/15,novelty/15,float(port),min(1.,sum(v.hand)/10),
           float(sum(v.hand)>7),min(1.,v.turn/100),float(q>.15),
           *(float(a.kind==k) for k in DEFER))
        rows.append((b,p,x))
    return rows

def configure(raw):
    if not isinstance(raw,dict) or set(raw)!={"weights","margin","mode"}:raise ValueError("Invalid site commitment")
    w,m,k=raw["weights"],raw["margin"],raw["mode"]
    if (not isinstance(w,list) or len(w)!=WIDTH or any(type(x) not in (float,int) or not isfinite(x) or abs(x)>25 for x in w)
        or type(m) not in (float,int) or not isfinite(m) or not 0<=m<=.5 or k not in ("fitted","heuristic")):
        raise ValueError("Invalid site commitment coefficients")
    return tuple(w),m,k

def predict(w,mode,x):
    return sum(u*v for u,v in zip(w,x)) if mode=="fitted" else (.47*x[2]+.10*x[4]+.17*x[1]-.10)

class SiteCommitmentBot(WinningOfferBot):
    def __init__(self,*args,offer,site_commitment,collect=False):
        super().__init__(*args,offer=offer)
        self.site_commitment=site_commitment
        self.collect=collect
        self.commitment_menu=()
        self.commitment_info=None
        self.committed_turn=None

    def choose(self,v):
        self.commitment_info=None
        self.commitment_menu=()
        queued=bool(self.cert_queue)
        a=super().choose(v)
        w,margin,mode=self.site_commitment
        if self.committed_turn==v.turn or (not self.collect and mode=="fitted" and not any(w)):return a
        self.commitment_menu=options(self,v,a,queued)
        if not self.commitment_menu:return a
        b,p,x=max(self.commitment_menu,key=lambda z:(predict(w,mode,z[2]),z[0].args))
        estimate=predict(w,mode,x)
        if estimate<=margin:b=a
        else:self.committed_turn=v.turn
        self.commitment_info=(a,b,p,estimate)
        return b

def make(seed,seat,c,collect=False):
    return SiteCommitmentBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),site_commitment=configure(c["site_commitment"]),collect=collect)

def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return make(seed,seat,c)
