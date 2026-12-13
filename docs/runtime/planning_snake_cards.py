"""Keep the released snake draft and tune development-card decisions afterwards."""
from planning_cards import CardPlanningBot, read_cards
from planning_snake import SnakePlanningBot, read_snake, policy as older_policy
from planning_v2 import LearnedPlanningBot, parameters


class SnakeCardBot(CardPlanningBot,SnakePlanningBot):
    def __init__(self,seed,seat,base,snake,cards):
        LearnedPlanningBot.__init__(self,seed,seat,base)
        self.lookahead=snake
        self.cards=cards
        self._counts={}


def policy(seed,seat,config):
    if config.get("architecture")!="planning-snake-cards-v1":
        return older_policy(seed,seat,config)
    return SnakeCardBot(seed,seat,parameters(config["parameters"]),
                        read_snake(config["snake"]),read_cards(config["cards"]))
