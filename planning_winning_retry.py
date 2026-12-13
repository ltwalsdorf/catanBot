"""Budget one second, independently certified quote after a direct refusal."""
from dataclasses import replace
from math import isfinite
from planning_commit_finish import (rebuilt, read_commit,
                                    read_cards,read_counter,read_defense,read_monopoly,read_premium,
                                    read_snake,parameters)
from planning_extended_finish import certificate
from planning_counteroffer import possible_builds
from planning_trade_defense import active_seat
from resource_tracker import change
from simulator import Action,COSTS,covers
from weighted_bot import build_deficit

from planning_winning_offer import BUNDLES, WinningOfferBot, read_offer, policy as older
ARCH="planning-winning-retry-v1"


def alternate(bot,v,max_pay,min_close,played,refused,limit):
    seat=v.seat
    if (v.phase!="main" or v.offer is not None or active_seat(v)!=seat or
            v.scores[seat] not in (8,9) or Action("offer") not in v.actions):
        return ()
    hands={p:bot.beliefs(p) for p in range(4) if p not in (seat,refused) and v.hand_sizes[p]}
    goals={p:tuple(COSTS[k] for k in possible_builds(v,p) if k in ("city","settlement")) for p in hands}
    if not hands:
        return ()
    own_goals=tuple(COSTS[k] for k in possible_builds(v,seat) if k in ("city","settlement"))
    funded=[g for n in range(1,max_pay+1) for g in BUNDLES[n] if covers(v.hand,g)]
    # Evaluate the opponent using only the highest-mass posterior hands. Omitted mass
    # reduces the estimated closure probability; never renormalize it away.
    spectra={p:(sorted(d.items(),key=lambda t:-t[1])[:32],sum(d.values())) for p,d in hands.items()}
    proposals=[]
    for give in funded:
        for take in (b for n in (1,2,3) if n==1 or sum(give)==1 for b in BUNDLES[n]):
            if any(x and y for x,y in zip(give,take)):
                continue
            h=change(v.hand,give,take)
            if sum(h)<2 and played:
                continue
            closeness=min((build_deficit(h,c) for c in own_goals),default=2)
            for p,(posterior,total) in spectra.items():
                if not total or sum(take)>v.hand_sizes[p]:
                    continue
                mass=0.
                delta=sum(give)-sum(take)
                for rh,w in posterior:
                    if not covers(rh,take):continue
                    new=change(rh,take,give)
                    imp=max((build_deficit(rh,c)-build_deficit(new,c) for c in goals[p]),default=0)
                    # This is only a ranking heuristic, not a claim of acceptance.
                    mass+=w*min(.95,max(.04,.37+.19*delta+.18*imp-.022*v.scores[seat]))
                close=mass/total
                if close>=min_close:
                    proposals.append((close + .045*(sum(take)-sum(give)) - .055*closeness,
                                      p,give,take,h,close))
    checked={}
    for _,p,give,take,h,close in sorted(proposals,reverse=True):
        if h not in checked:
            if len(checked)>=limit:return ()
            n=list(v.hand_sizes);n[seat]=sum(h);n[p]+=sum(give)-sum(take)
            w=rebuilt(replace(v,hand=h,hand_sizes=tuple(n)),played)
            checked[h]=certificate(w,4,True,True,420)
        if checked[h]:
            return Action("offer",(p,give,take)),checked[h],close
    return ()


def read(c):
    if not isinstance(c,dict) or set(c)!={"close","limit","points","pay"}:
        raise ValueError("Invalid winning retry settings")
    x,n,p,w=(c[k] for k in ("close","limit","points","pay"))
    if (type(x) not in (int,float) or not isfinite(x) or not .05<=x<=.40 or
        type(n) is not int or not 8<=n<=32 or type(p) is not int or p not in (8,9) or
        type(w) is not int or w not in (1,2,3)):
        raise ValueError("Invalid winning retry bounds")
    return x,n,p,w


class Refusal:
    def __init__(self):
        self.initial=None
        self.refused=None
        self.used=False

    def nominate(self,a,turn):
        if not self.used:
            self.initial=(turn,*a.args)

    def observe(self,events):
        for e in events:
            if e.kind=="turn":
                self.initial=self.refused=None
                self.used=False
            elif e.kind=="reject" and self.initial is not None:
                if e.data[0]==self.initial[1]:
                    self.refused=self.initial[:2]
                # Only a direct decline; a counter or maker cancellation
                # never creates a second attempt.
                self.initial=None
            elif e.kind in ("counter","trade","cancel","accept","win"):
                self.initial=self.refused=None


class WinningRetryBot(WinningOfferBot):
    def __init__(self,*a,retry,**kw):
        super().__init__(*a,**kw)
        self.retry=retry
        self.refusal=Refusal()

    def observe(self,v):
        super().observe(v)
        self.refusal.observe(v.events)

    def choose(self,v):
        a=super().choose(v)
        self.last_winning_retry=()
        q=self.last_winning_quote
        if q:
            self.refusal.nominate(a,v.turn)
            return a
        c,limit,pts,pay=self.retry
        state=self.refusal.refused
        if (state is None or state[0]!=v.turn or self.refusal.used or a.kind!="end" or
                v.phase!="main" or v.offer is not None or self.last_certificate or v.scores[v.seat]<pts):
            return a
        self.refusal.used=True
        self.refusal.refused=None
        alt=alternate(self,v,pay,c,self.dev_played or not self.dev_history_seen,state[1],limit)
        if not alt:return a
        self.last_winning_retry=(*alt,state[1])
        self.last_winning_quote=alt
        # Proof is hypothetical until that recipient actually agrees; the
        # original champion verifies the suffix again during confirmation.
        assert not self.cert_queue and self.last_offer==v.turn
        return alt[0]


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return WinningRetryBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),read_cards(c["cards"]),
        read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),read_premium(c["trade_premium"]),
        read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),offer=read_offer(c["winning_offer"]),
        retry=read(c["winning_retry"]))
