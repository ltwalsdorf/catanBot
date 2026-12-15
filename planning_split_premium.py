"""Learn distinct constraints for proactive premiums and replies to real offers."""
from planning_winning_offer import (WinningOfferBot,policy as older,parameters,read_snake,
    read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-split-premium-v1"


def configure(c,base):
    fields=("minimum","premium","scarcity","protection")
    if (not isinstance(c,dict) or set(c)!={"open","reply"} or any(
            not isinstance(c[k],dict) or set(c[k])!=set(fields) for k in c)):
        raise ValueError("Invalid split premium configuration")
    return tuple(read_premium({**vars(base),**c[k]}) for k in ("open","reply"))


class SplitPremiumBot(WinningOfferBot):
    def __init__(self,*args,offer,split):
        super().__init__(*args,offer=offer)
        self.open_profile,self.reply_profile=split
        self.premium_menus=[0,0]

    def premium_options(self,v,rival,outgoing,hint,proactive=False):
        # Materialize inside the scope; the surrounding policy, ordinary
        # offers, proof search, and later trade confirmation keep base weights.
        root=self.premium
        slot=0 if proactive else 1
        if v.scores[v.seat]<8 and max(v.scores)<9:
            self.premium=self.open_profile if proactive else self.reply_profile
        try:
            result=tuple(super().premium_options(v,rival,outgoing,hint,proactive))
        finally:
            self.premium=root
        if result:self.premium_menus[slot]+=1
        yield from result


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    p=read_premium(c["trade_premium"])
    return SplitPremiumBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        p,read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),split=configure(c["split_premium"],p))
