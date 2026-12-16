"""Compose frozen ordinary trade, purchase and robber heads without rewriting proofs."""
from planning_robber_duration import DurationBot,read as read_duration
from planning_pace_response import PaceBot,read as read_pace
from planning_trade_memory import TradeMemoryBot,QuoteBook,read as read_memory
from planning_winning_offer import (WinningOfferBot, policy as older, parameters,
    read_snake,read_cards,read_counter,read_monopoly,read_premium,read_defense,read_commit,read_offer)

ARCH="planning-specialist-stack-v1"
ORDER=("memory","pace","duration")


class StackBot(TradeMemoryBot,PaceBot,DurationBot):
    """Only one module can replace the chosen action in each scoped phase."""
    def __init__(self,*args,offer,stack):
        WinningOfferBot.__init__(self,*args,offer=offer)
        self.modules=tuple(stack["enabled"])
        memory,pace,duration=read_memory(stack["memory"]),read_pace(stack["pace"]),read_duration(stack["duration"])
        self.memory=memory if self.modules[0] else (*memory[:2],0.)
        self.pace=pace if self.modules[1] else (pace[0],0.,pace[2])
        self.duration=duration if self.modules[2] else (duration[0],0.)
        self.quotes=QuoteBook()
        self.memory_info=None
        self._quote_menu=None
        self.pace_info=None
        self.last_pace_turn=None
        self.pre_roll=True
        self.duration_info=None


def read(stack):
    if not isinstance(stack,dict) or set(stack)!={"enabled",*ORDER}:
        raise ValueError("Invalid specialist stack")
    x=stack["enabled"]
    if not isinstance(x,list) or len(x)!=len(ORDER) or any(type(v) is not bool for v in x):
        raise ValueError("Invalid specialist activation mask")
    return stack


def policy(seed,seat,c):
    if c.get("architecture")!=ARCH:return older(seed,seat,c)
    return StackBot(seed,seat,parameters(c["parameters"]),read_snake(c["snake"]),
        read_cards(c["cards"]),read_counter(c["counteroffer"]),read_monopoly(c["monopoly"]),
        read_premium(c["trade_premium"]),read_defense(c["trade_defense"]),read_commit(c["commit_finish"]),
        offer=read_offer(c["winning_offer"]),stack=read(c["specialist_stack"]))
