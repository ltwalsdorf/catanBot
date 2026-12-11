"""Observable exchange features for the neural policy."""
from resource_tracker import change
from simulator import COSTS, bank_rate, bundle
from weighted_bot import build_deficit, build_objectives, hand_progress

KINDS_WITH_EXCHANGES = ("offer", "counter", "bank", "accept", "confirm")
TRADE_STATE_SIZE = 2*len(KINDS_WITH_EXCHANGES)
TRADE_DETAIL_SIZE = 2 + len(COSTS)


def exchange_terms(view, action):
    if action.kind in ("offer", "counter"):
        return action.args
    if action.kind == "bank":
        outgoing, incoming = action.args
        quantity = bank_rate(view.board.ports, view.buildings, view.seat, outgoing)
        return None, bundle([outgoing]*quantity), bundle([incoming])
    offer = view.offer
    if view.seat == offer.maker:
        return offer.target, offer.give, offer.take
    return offer.maker, offer.take, offer.give


class TradeFeatures:
    def __init__(self, view, tracker, groups):
        self.details = {}
        self.summary = []
        if not any(group and group[0].kind in KINDS_WITH_EXCHANGES for group in groups.values()):
            self.summary = [0.0]*TRADE_STATE_SIZE
            return

        objectives = build_objectives(view)
        before = hand_progress(view.hand, objectives)
        deficits = [build_deficit(view.hand, cost) for cost in COSTS.values()]
        moves = {group[0].kind: group for group in groups.values()}
        progress = {}
        afford = {}
        for kind in KINDS_WITH_EXCHANGES:
            weighted_gains = []
            for action in moves.get(kind, ()):
                rival, give, take = exchange_terms(view, action)
                if (give, take) not in progress:
                    after = change(view.hand, give, take)
                    deltas = [n - build_deficit(after, cost)
                              for n, cost in zip(deficits, COSTS.values())]
                    progress[give, take] = (hand_progress(after, objectives)-before, deltas)
                gain, deltas = progress[give, take]
                chance = 1.0
                if kind in ("offer", "counter"):
                    key = rival, take
                    if key not in afford:
                        afford[key] = tracker.afford_probability(rival, take)
                    chance = afford[key]
                threat = max(0, view.scores[rival] - 5) if rival is not None else 0
                net = gain - threat*(0.12 + 0.08*sum(give))
                self.details[action] = (gain/5, threat/5, *(d/4 for d in deltas))
                weighted_gains.append(net*chance)
            self.summary.extend((max(weighted_gains, default=0)/5,
                                 sum(gain > 0 for gain in weighted_gains)/len(weighted_gains)
                                 if weighted_gains else 0.0))
