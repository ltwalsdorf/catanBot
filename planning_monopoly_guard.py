"""Protect end-of-turn resource holdings against rival Monopoly exposure."""
from math import comb,isfinite
from planning_certified_finish import advance,initial
from planning_trade_defense import active_seat
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-monopoly-guard-v1"
KINDS=("road","city","settlement","bank","end")

def held_probability(pool,remaining,slots):
    """Exchangeable unseen-deck prior, not a claim about actual rival cards."""
    if pool<=0 or remaining<=0 or slots<=0:return 0.
    slots=min(pool,slots)
    remaining=min(pool,remaining)
    return 1.-comb(pool-remaining,slots)/comb(pool,slots)

def public_risk(bot,v):
    p=v.seat
    slots=sum(n for q,n in enumerate(v.development_sizes) if q!=p)
    unknown=slots+v.development_remaining
    unseen=2-bot.monopoly_spent-sum(k=="monopoly" for k,_ in v.development)
    if unseen<=0 or not slots:return ()
    unknown_cards=[]
    for q,n in enumerate(v.development_sizes):
        if q==p or not n:continue
        prob=held_probability(unknown,unseen,n)
        if not prob:continue
        # Rival's own resources are not a reward to steal; only use beliefs.
        belief=bot.beliefs(q)
        total=sum(belief.values())
        m=tuple(sum(h[r]*w for h,w in belief.items())/total for r in range(5)) if total else tuple(v.hand_sizes[q]/5 for _ in range(5))
        delay=(q-p)%4
        unknown_cards.append((prob*(1.-.14*(delay-1)),m))
    return tuple(unknown_cards)

def exposure(hand,bank,peers,conditioned):
    if not conditioned:
        return .27*max(0,max(hand)-1) + .035*sum(max(0,n-2) for n in hand)
    score=0.
    for chance,held in peers:
        appeal=[max(0.,19-n-q-1.5)**2 for n,q in zip(bank,held)]
        total=sum(appeal)
        if total:score+=chance*sum(w*max(0,h-.5) for w,h in zip(appeal,hand))/total
    return score

def choices(bot,v,a,locked=False):
    if (locked or bot.last_certificate or bot.last_winning_quote or a.kind not in KINDS or
        v.phase!="main" or v.offer is not None or v.seat!=active_seat(v) or max(v.scores)>=9 or
        sum(v.hand)<6 or max(v.hand)<3 or not 14<=v.turn<=155):
        return ()
    root=initial(v)
    def after(z):return root if z.kind=="end" else advance(root,v.seat,v.board,z)
    base=bot.score(v,a)
    if base>=100:return ()
    alts=[]
    for z in v.actions:
        if z==a or z.kind not in KINDS or (a.kind in ("settlement","city") and z.kind not in ("settlement","city")):
            continue
        d=bot.score(v,z)-base
        if d+base>=100:return ()
        if d>=-1.75:alts.append((d,z))
    if not alts:return ()
    return ((a,0.,after(a)),*((z,d,after(z)) for d,z in sorted(alts,key=lambda i:-i[0])[:6]))

def configure(raw):
    if not isinstance(raw,dict) or set(raw)!={"conditioned","mix","floor"} or type(raw["conditioned"]) is not bool:
        raise ValueError("Invalid Monopoly guard")
    x,f=raw["mix"],raw["floor"]
    if any(type(q) not in (int,float) or not isfinite(q) for q in (x,f)) or not 0<=x<=5 or not 0<=f<=.35:
        raise ValueError("Invalid Monopoly guard bounds")
    return raw["conditioned"],x,f

class MonopolyGuardBot(WinningOfferBot):
    def __init__(self,*args,offer,guard):
        super().__init__(*args,offer=offer)
        self.guard=guard
        self.monopoly_spent=0
        self.guard_info=None
        self.guard_turn=None
    def observe(self,v):
        super().observe(v)
        self.monopoly_spent+=sum(e.kind=="development" and e.data[1]=="monopoly" for e in v.events)
    def choose(self,v):
        lock=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        self.guard_info=None
        if self.guard_turn==v.turn:return a
        rows=choices(self,v,a,lock)
        if not rows:return a
        f,s,floor=self.guard
        peers=public_risk(self,v)
        def pick(c):
            def risk(row):return exposure(row[2].hand,row[2].bank,peers,c)
            base=risk(rows[0])
            scored=[(d+s*(base-risk((b,d,x))),b,base-risk((b,d,x))) for b,d,x in rows[1:]]
            gain,b,reduction=max(scored,key=lambda r:r[0])
            return (b if gain>floor and reduction>.01 else a,gain)
        g,rg=pick(True);h,rh=pick(False)
        m=g if f else h
        if m!=a:self.guard_turn=v.turn
        self.guard_info=(a,m,g,h,rg,rh,len(peers))
        return m

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return older(seed,seat,cfg)
    return MonopolyGuardBot(seed,seat,parameters(cfg["parameters"]),read_snake(cfg["snake"]),
        read_cards(cfg["cards"]),read_counter(cfg["counteroffer"]),read_monopoly(cfg["monopoly"]),
        read_premium(cfg["trade_premium"]),read_defense(cfg["trade_defense"]),read_commit(cfg["commit_finish"]),
        offer=read_offer(cfg["winning_offer"]),guard=configure(cfg["monopoly_guard"]))
