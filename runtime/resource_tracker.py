"""Infer joint resource hands from consecutive player-visible observations."""
from collections import defaultdict
from itertools import product
from math import fsum

from simulator import SEATS, ZERO, Observation, ResourceObservation, covers

RESOURCE_TYPES = range(len(ZERO))


def change(hand, give=ZERO, take=ZERO):
    return tuple(n - outgoing + incoming for n, outgoing, incoming in zip(hand, give, take))


def replace(hands, seat, hand):
    return hands[:seat] + (hand,) + hands[seat+1:]


def discard_choices(hand, size):
    return [cards for cards in product(*(range(min(n, size)+1) for n in hand))
            if sum(cards) == size]


def event_updates(hands, event, known):
    """Yield resulting joint hands and their likelihood for a visible event."""
    kind, data = event.kind, event.data
    if kind == "steal":
        thief, victim = data
        hand = hands[victim]
        total = sum(hand)
        candidates = (known.data[2],) if known else RESOURCE_TYPES
        for resource in candidates:
            if hand[resource]:
                card = tuple(int(r == resource) for r in RESOURCE_TYPES)
                after_loss = replace(hands, victim, change(hand, give=card))
                yield replace(after_loss, thief, change(hands[thief], take=card)), hand[resource]/total
    elif kind == "discard":
        seat, size = data
        hand = hands[seat]
        if known:
            cards = known.data[1]
            if covers(hand, cards):
                yield replace(hands, seat, change(hand, give=cards)), 1
        else:
            choices = discard_choices(hand, size)
            for cards in choices:
                yield replace(hands, seat, change(hand, give=cards)), 1/len(choices)
    elif kind == "monopoly":
        seat, resource = data
        total = sum(hand[resource] for hand in hands)
        yield tuple(hand[:resource] + (total if p == seat else 0,) + hand[resource+1:]
                    for p, hand in enumerate(hands)), 1
    elif kind == "trade":
        offer, = data
        maker, target = offer.maker, offer.target
        if covers(hands[maker], offer.give) and covers(hands[target], offer.take):
            updated = replace(hands, maker, change(hands[maker], offer.give, offer.take))
            yield replace(updated, target, change(hands[target], offer.take, offer.give)), 1
    else:
        seat = data[0]
        if kind == "gain":
            give, take = ZERO, data[1]
        elif kind == "bank_trade":
            give, take = data[1:]
        else:
            give, take = data[-1], ZERO
        if covers(hands[seat], give):
            yield replace(hands, seat, change(hands[seat], give, take)), 1


RESOURCE_EVENTS = {"gain", "build", "buy", "bank_trade", "trade", "monopoly", "steal", "discard"}
DETAIL_EVENTS = {"steal": "stolen_resource", "discard": "discard_cards"}


class ResourceTracker:
    """One seat's belief, initialized before setup and updated once per action."""

    def __init__(self, seat):
        self.seat = seat
        self._weights = {(ZERO,)*len(SEATS): 1.0}

    def update(self, observation: Observation | ResourceObservation):
        """Consume the unseen events and visible card counts from one completed action."""
        if observation.seat != self.seat:
            raise ValueError("Observation belongs to a different seat")
        weights = self._weights
        events = observation.events
        for index, event in enumerate(events):
            if event.kind not in RESOURCE_EVENTS:
                continue
            detail = None
            if (event.kind in DETAIL_EVENTS and index+1 < len(events)
                    and events[index+1].kind == DETAIL_EVENTS[event.kind]):
                detail = events[index+1]
            updated = defaultdict(float)
            for hands, weight in weights.items():
                for outcome, likelihood in event_updates(hands, event, detail):
                    updated[outcome] += weight * likelihood
            weights = updated
        consistent = {
            hands: weight for hands, weight in weights.items()
            if hands[self.seat] == observation.hand
            and tuple(map(sum, hands)) == observation.hand_sizes
            and all(sum(hand[r] for hand in hands) == 19 - observation.bank[r]
                    for r in RESOURCE_TYPES)
        }
        total = fsum(consistent.values())
        if not total:
            raise ValueError("No resource hands fit the observation")
        self._weights = {hands: weight/total for hands, weight in consistent.items()}

    def joint_probability(self, hands):
        return self._weights.get(hands, 0.0)

    def hand_probabilities(self, seat):
        probabilities = defaultdict(float)
        for hands, weight in self._weights.items():
            probabilities[hands[seat]] += weight
        return dict(probabilities)

    def expected_counts(self, seat):
        probabilities = self.hand_probabilities(seat)
        return tuple(fsum(hand[r]*weight for hand, weight in probabilities.items())
                     for r in RESOURCE_TYPES)

    def afford_probability(self, seat, cost):
        return fsum(weight for hand, weight in self.hand_probabilities(seat).items()
                    if covers(hand, cost))
