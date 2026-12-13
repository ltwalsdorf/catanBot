"""Price a legal bank exchange against a predeclared, contested settlement."""
from functools import lru_cache
from math import isfinite
from board import NEIGHBORS
from planning_road_frontier import reachable
from planning_snake import board_features
from planning_v2 import production
from planning_winning_offer import WinningOfferBot, policy as older, parameters, read_snake, read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer
from simulator import COSTS, bank_rate

ARCH="planning-claim-bank-v1"
FEATURES=("bias","quality","rival_edges","rival_score","self_edges","deficit_after","scarce_receipt",
          "pay_rate","score_margin","baseline_buy","baseline_bank","resource_gap_removed","draft_age")


@lru_cache(maxsize=12288)
def relative_targets(b,r,actor):
    risks=[]
    for s in range(4):
        if s!=actor:
            risks.append((s,dict(reachable(b,r,s,1))))
    out=[]
    for site,dist in reachable(b,r,actor,1):
        threats=[(d,s,t) for s,m in risks for t in (site,*NEIGHBORS[site]) if (d:=m.get(t)) is not None]
        if threats:
            out.append((site,dist,tuple(sorted(threats))))
    return tuple(out)


def options(bot,v,anchor,protected=False):
    if (protected or bot.last_certificate or bot.last_winning_quote or v.phase!="main" or v.offer is not None or
        v.seat!=v.turn%4 or not 6<=v.turn<=64 or max(v.scores)>=8 or anchor.kind not in ("end","buy","bank") or
        any(a.kind in ("city","settlement") for a in v.actions)):
        return ()
    quotes=[a for a in v.actions if a.kind=="bank" and a!=anchor]
    if not quotes:return ()
    p=v.seat
    rates=production(v.board,v.buildings,v.robber)[p]
    profiles=board_features(v.board)
    def after(a):
        give,take=a.args
        result=list(v.hand)
        result[give]-=bank_rate(v.board.ports,v.buildings,p,give)
        result[take]+=1
        return tuple(result)
    base=after(anchor) if anchor.kind=="bank" else (
        tuple(n-c for n,c in zip(v.hand,COSTS["buy"])) if anchor.kind=="buy" else v.hand)
    targets=[]
    for site,dist,threats in relative_targets(v.buildings,v.roads,p):
        c=tuple(x+dist*y for x,y in zip(COSTS["settlement"],COSTS["road"]))
        gap=sum(max(0,c0-n) for c0,n in zip(c,v.hand))
        # Exclude exact same-turn conversions; this tests committed inputs, not
        # a shortened version of an existing deterministic finish search.
        if not 2<=gap<=3:continue
        r=profiles[site][0]
        quality=(sum(r)+1.3*sum(x>0 and rates[i]<=.10 for i,x in enumerate(r))+1.4*bool(profiles[site][2]))/14
        d,s,t=threats[0]
        targets.append((quality-.16*dist-.05*d,site,dist,d,s,t,c,gap,quality))
    if not targets:return ()
    # Select one public site independently of the eventual bank action or
    # either branch outcome. Never compare each arm's favorite after the roll.
    _,site,dist,d,s,t,c,gap,quality=max(targets,key=lambda t:(t[0],-t[1]))
    baseline_gap=sum(max(0,c0-n) for c0,n in zip(c,base))
    before_score=bot.score(v,anchor)
    rows=[]
    for a in quotes:
        give,take=a.args
        h=after(a)
        if h[give]<c[give] or v.hand[take]>=c[take]:continue
        gap_after=sum(max(0,c0-n) for c0,n in zip(c,h))
        if not 0<gap_after<gap or baseline_gap<=gap_after:
            continue
        rate=bank_rate(v.board.ports,v.buildings,p,give)
        delta=bot.score(v,a)-before_score
        if delta<-2.8:continue
        x=(1.,quality,d/2.,v.scores[s]/7.,dist,gap_after/3.,max(0,.3-rates[take])*3.33,
           (rate-2)/2,delta/3,float(anchor.kind=="buy"),float(anchor.kind=="bank"),
           min(4,baseline_gap-gap_after)/4,v.turn/64.)
        rows.append((a,site,dist,s,t,x))
    return tuple(sorted(rows,key=lambda z:(-z[-1][6],-z[-1][8],z[0].args)))


def read(raw):
    if not isinstance(raw,dict) or set(raw)!={"weights","floor"}:
        raise ValueError("Invalid claim bank settings")
    w,f=raw["weights"],raw["floor"]
    if (not isinstance(w,list) or len(w)!=len(FEATURES) or any(type(x) not in (int,float) or not isfinite(x)
            or abs(x)>12 for x in w) or type(f) not in (int,float) or not isfinite(f) or not 0<=f<=2):
        raise ValueError("Invalid claim bank coefficients")
    return tuple(w),f


class ClaimBankBot(WinningOfferBot):
    def __init__(self,*a,claim_bank,**kw):
        super().__init__(*a,**kw)
        self.claim_bank=claim_bank
        self.changed_turn=-1

    def choose(self,v):
        self.last_claim_bank=()
        protected=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        anchor=super().choose(v)
        w,f=self.claim_bank
        if self.changed_turn==v.turn or not any(w):return anchor
        rows=options(self,v,anchor,protected)
        if not rows:return anchor
        def valuation(row):return sum(a*b for a,b in zip(w,row[-1]))
        win=max(rows,key=valuation)
        value=valuation(win)
        if value<=f:return anchor
        self.changed_turn=v.turn
        self.last_claim_bank=anchor,*win[:-1],value
        return win[0]


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return ClaimBankBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),read_cards(c["cards"]),
        read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),read_premium(c["trade_premium"]),
        read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),offer=read_offer(c["winning_offer"]),
        claim_bank=read(c["claim_bank"]))
