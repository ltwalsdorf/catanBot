"""Candidate settlement features observable during opening placement."""
from board import INCIDENT, RESOURCES, TOUCHES, road_expansion_sites

OPENING_DETAIL_SIZE = 4*len(RESOURCES) + 4


def production(view, sites):
    counts = [0]*len(RESOURCES)
    for site in sites:
        for tile in TOUCHES[site]:
            resource = view.board.resources[tile]
            if resource is not None:
                counts[resource] += 6 - abs(7 - view.board.numbers[tile])
    return counts


def opening_details(view, options):
    if view.phase != "setup_settlement":
        return [(0.0,)*OPENING_DETAIL_SIZE]*len(options)

    existing = [v for v, building in enumerate(view.buildings)
                if building and building[0] == view.seat]
    first_production = production(view, existing)
    details = []
    for action in options:
        site, = action.args
        current = production(view, (site,))
        combined = [a + b for a, b in zip(first_production, current)]
        starting = [0]*len(RESOURCES)
        if existing:
            for tile in TOUCHES[site]:
                resource = view.board.resources[tile]
                if resource is not None:
                    starting[resource] += 1

        buildings = list(view.buildings)
        buildings[site] = (view.seat, 1)
        placed = tuple(buildings)
        reachable = {}
        for edge in INCIDENT[site]:
            if view.roads[edge] is None:
                for target, distance in road_expansion_sites(placed, view.roads, view.seat, edge):
                    reachable[target] = min(reachable.get(target, distance), distance)
        best_expansion = max((sum(production(view, (target,))) / (1 + distance)
                              for target, distance in reachable.items()), default=0)
        details.append((
            *(n/15 for n in current),
            *(n/30 for n in combined),
            *(float(n > 0 and old == 0) for n, old in zip(current, first_production)),
            *(n/3 for n in starting),
            sum(current)/15,
            sum(n > 0 for n in combined)/len(RESOURCES),
            sum(distance <= 1 for distance in reachable.values())/len(view.buildings),
            best_expansion/15,
        ))
    return details
