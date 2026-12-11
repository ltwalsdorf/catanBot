"""Road planning inputs computed from the public board and available actions."""
from functools import lru_cache

from board import POINTS, road_expansion_sites
from simulator import Game, SEATS, longest_road
from weighted_bot import PLANNING_WEIGHTS, settlement_value

ROAD_STATE_SIZE = 6
ROAD_DETAIL_SIZE = 6 + len(POINTS)


@lru_cache(maxsize=4096)
def road_lengths(buildings, roads):
    return tuple(longest_road(buildings, roads, seat) for seat in SEATS)


@lru_cache(maxsize=4096)
def projected_length(buildings, roads, seat, edge):
    projected = list(roads)
    projected[edge] = seat
    return longest_road(buildings, projected, seat)


def opens_settlement_site(view, edge):
    return any(distance == 0 for _, distance in
               road_expansion_sites(view.buildings, view.roads, view.seat, edge))


class RoadFeatures:
    def __init__(self, view, groups):
        self.details = {}
        self.summary = (0.0,)*ROAD_STATE_SIZE
        options = next((group for group in groups.values() if group[0].kind == "road"), ())
        if not options:
            return
        seat = view.seat
        counts = road_lengths(view.buildings, view.roads)
        rival = max(counts[p] for p in SEATS if p != seat)
        quality = {}
        best_opportunities = []
        for action in options:
            edge, = action.args
            reachable = road_expansion_sites(view.buildings, view.roads, seat, edge)
            distances = [0.0]*len(POINTS)
            best = 0.0
            opens_now = False
            for site, distance in reachable:
                if site not in quality:
                    quality[site] = settlement_value(view, site, PLANNING_WEIGHTS)
                best = max(best, quality[site]/(1 + 1.5*distance))
                distances[site] = 1/(1 + distance)
                opens_now |= distance == 0

            length = projected_length(view.buildings, view.roads, seat, edge)
            updated = list(counts)
            updated[seat] = length
            claims = (view.road_award != seat and
                      Game.award(updated, 5, view.road_award) == seat)
            wins = claims and view.scores[seat] >= 8
            opportunity = (best/10, float(opens_now), (length-counts[seat])/15,
                           float(claims), float(wins))
            self.details[action] = (*opportunity, length/15, *distances)
            best_opportunities.append(opportunity)
        self.summary = (*(max(values) for values in zip(*best_opportunities)), rival/15)
