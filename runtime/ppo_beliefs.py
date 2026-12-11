"""Decision-specific probabilities derived from the acting seat's hand tracker."""
from functools import lru_cache
from math import fsum

from simulator import COSTS, SEATS, ZERO, bundle, covers
from resource_tracker import change
from weighted_bot import build_objectives, hand_progress

BUILDS = ("settlement", "city", "buy")
BELIEF_STATE_SIZE = (len(SEATS)-1)*len(BUILDS)
BELIEF_DETAIL_SIZE = len(ZERO) + 1
SINGLE_RESOURCES = tuple(bundle([r]) for r in range(len(ZERO)))


@lru_cache(maxsize=8192)
def affordable_builds(hand):
    return tuple(covers(hand, COSTS[kind]) for kind in BUILDS)


def opponent_affordability(view, tracker):
    probabilities = []
    for offset in range(1, len(SEATS)):
        seat = (view.seat + offset) % len(SEATS)
        possible = [(affordable_builds(hand), weight)
                    for hand, weight in tracker.hand_probabilities(seat).items()]
        probabilities.extend(fsum(weight for allowed, weight in possible if allowed[i])
                             for i in range(len(BUILDS)))
    return probabilities


def robber_details(view, options, tracker):
    empty = (0.0,)*BELIEF_DETAIL_SIZE
    if options[0].kind != "robber":
        return [empty]*len(options)

    objectives = build_objectives(view)
    before = hand_progress(view.hand, objectives)
    gains = [hand_progress(change(view.hand, take=card), objectives)-before
             for card in SINGLE_RESOURCES]
    targets = {None: empty}
    for option in options:
        _, victim = option.args
        if victim not in targets:
            chances = tuple(n/view.hand_sizes[victim] for n in tracker.expected_counts(victim))
            expected = fsum(chance*gain for chance, gain in zip(chances, gains))
            targets[victim] = (*chances, expected/5)
    return [targets[option.args[1]] for option in options]
