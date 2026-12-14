"""Discount a robber move's blocking value when a public Knight response is likely."""
from math import exp, isfinite
from board import TILES
from planning_winning_offer import (WinningOfferBot, policy as older, parameters, read_snake,
    read_cards, read_counter, read_monopoly, read_premium, read_defense, read_commit, read_offer)

ARCH="planning-robber-duration-v1"
FIELDS=("bias","held_dev","held_two","army_urgency","points","blocked_income",
        "blocked_x_held","other_blocked")
GENERAL=5


def footprint(v,t):
    n=v.board.numbers[t]
    q=(6-abs(7-n))/5 if n else 0.
    count=[0]*4
    for i in TILES[t]:
        if v.buildings[i]:
            s,b=v.buildings[i];count[s]+=b*q
    return tuple(count)


def features(v,seat,counts):
    held=min(4,v.development_sizes[seat])
    target=max(3,1+max(v.knights_played[s] for s in range(4) if s!=seat))
    urgency=float(v.army_award!=seat and v.knights_played[seat]+1>=target)
    own=min(3.,counts[seat])
    others=min(3.,sum(counts)-counts[seat])
    return (1.,held/3.,float(held>=2),urgency,v.scores[seat]/9,
            own,own*held/3.,others)


def probability(v,seat,counts,w):
    if not v.development_sizes[seat]:return 0.
    z=sum(a*b for a,b in zip(w,features(v,seat,counts)))
    return min(.94,1/(1+exp(-max(-35.,min(35.,z)))))


def rolls(v, counts, w, pre, horizon=6):
    """Expected credited production rolls, not a prediction of later robber placement."""
    survived=1.
    total=0.
    for idx in range(horizon):
        s=(v.seat+idx+int(not pre))%4
        # This turn's already selected pre-roll Knight uses up the allowance.
        # If another seat returns on lap two, use its current public hand count
        # only as a frozen-state approximation.
        if idx or not pre or s!=v.seat:
            survived*=1-probability(v,s,counts,w)
        survived*=5/6   # seven neither pays production nor preserves this block
        total+=survived
    return total


def read(raw):
    if not isinstance(raw,dict) or set(raw)!={"weights","scale"}:
        raise ValueError("Invalid robber-duration configuration")
    w,s=raw["weights"],raw["scale"]
    if (not isinstance(w,list) or len(w)!=len(FIELDS) or any(
        type(x) not in (int,float) or not isfinite(x) or abs(x)>20 for x in w
    ) or type(s) not in (int,float) or not isfinite(s) or not 0<=s<=8):
        raise ValueError("Out-of-range robber-duration configuration")
    return tuple(w),s


class DurationBot(WinningOfferBot):
    def __init__(self,*args,offer,duration):
        super().__init__(*args,offer=offer)
        self.duration=duration
        self.pre_roll=True
        self.duration_info=None

    def observe(self,v):
        super().observe(v)
        for e in v.events:
            if e.kind=="turn":self.pre_roll=True
            elif e.kind=="roll":self.pre_roll=False

    def choose(self,v):
        locked=bool(self.cert_queue and self.cert_turn==v.turn and self.cert_queue[0] in v.actions)
        a=super().choose(v)
        self.duration_info=None
        w,scale=self.duration
        if not scale or locked or self.last_certificate or self.last_winning_quote or a.kind!="robber":
            return a
        rows={}
        # Normalize to no-Knight survival. The same calibrated candidate is
        # evaluated with a separate no-footprint control, never as a release opponent.
        nominal=sum((5/6)**i for i in range(1,7))
        for b in v.actions:
            if b.kind!="robber":continue
            t,_=b.args
            if t not in rows:
                counts=footprint(v,t)
                net=sum(c*(-2. if s==v.seat else .30+v.scores[s]/6) for s,c in enumerate(counts))
                rows[t]=(rolls(v,counts,w,self.pre_roll),net)
        def new(b):
            duration,net=rows[b.args[0]]
            return self.score(v,b)+scale*net*(duration/nominal-1.)
        b=max((b for b in v.actions if b.kind=="robber"),key=lambda b:(new(b),b==a))
        self.duration_info=(a,b,rows[a.args[0]][0],rows[b.args[0]][0])
        return b


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return DurationBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),duration=read(c["robber_duration"]))
