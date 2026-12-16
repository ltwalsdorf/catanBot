"""Combine separately testable development and trade policy components."""
from planning_cards import CardPlanningBot, read_cards
from planning_trade import TradePlanningBot, read_trade
from planning_v2 import LearnedPlanningBot, parameters


class SynergyPlanningBot(CardPlanningBot, TradePlanningBot):
    def __init__(self,seed,seat,base,cards,trade):
        # Composed hooks share one tracker and one RNG. The two individual
        # constructors aren't cooperative, so initialize the common base once.
        LearnedPlanningBot.__init__(self,seed,seat,base)
        self.cards=cards
        self.trade=trade
        self._counts={}
        self._belief={}


def policy(seed,seat,config):
    arch=config.get("architecture")
    base=parameters(config["parameters"])
    if arch=="planning-synergy-v1":
        return SynergyPlanningBot(seed,seat,base,read_cards(config["cards"]),read_trade(config["trade"]))
    if arch=="planning-v2":
        return LearnedPlanningBot(seed,seat,base)
    raise ValueError("Unsupported planning architecture")
