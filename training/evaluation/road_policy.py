"""An experimental override for roads that immediately open a settlement site."""
from ppo_policy import PpoBot
from ppo_road import opens_settlement_site
from weighted_bot import PLANNING_WEIGHTS, WeightedBot


class SettlementRoadOverrideBot(PpoBot):
    def __init__(self, model, seed, seat):
        super().__init__(model, seed, seat)
        self.planner = WeightedBot(seed, seat, PLANNING_WEIGHTS)
        self.planner.tracker = self.tracker

    def finish_choice(self, view, action, **context):
        if view.phase == "main" and action.kind == "road":
            self.planner.last_offer = self.last_offer
            alternative = self.planner.choose(view)
            if opens_settlement_site(view, action.args[0]):
                action = alternative
        return super().finish_choice(view, action, **context)
