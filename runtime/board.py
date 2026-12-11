"""Geometry and seeded setup for the four-player base game."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

RESOURCES = ("wood", "brick", "sheep", "wheat", "ore")
CORNERS = ((1, 1), (0, 2), (-1, 1), (-1, -1), (0, -2), (1, -1))
CENTERS = tuple((2*q+r, 3*r) for q in range(-2, 3) for r in range(-2, 3)
                if abs(q+r) <= 2)
POINTS = tuple(sorted({(x+a, y+b) for x, y in CENTERS for a, b in CORNERS}))
TILES = tuple(tuple(POINTS.index((x+a, y+b)) for a, b in CORNERS) for x, y in CENTERS)
RINGS = tuple(tuple(tuple(sorted((v, tile[(i+1) % 6]))) for i, v in enumerate(tile))
              for tile in TILES)
EDGES = tuple(sorted(set().union(*map(set, RINGS))))
INCIDENT = tuple(tuple(i for i, edge in enumerate(EDGES) if v in edge)
                 for v in range(len(POINTS)))
NEIGHBORS = tuple(tuple(next(u for u in EDGES[e] if u != v) for e in edges)
                  for v, edges in enumerate(INCIDENT))
TOUCHES = tuple(tuple(i for i, tile in enumerate(TILES) if v in tile)
                for v in range(len(POINTS)))
COAST = tuple(edge for edge in EDGES if sum(edge in ring for ring in RINGS) == 1)
TILE_NEIGHBORS = tuple((i, j) for i, j in combinations(range(19), 2)
                       if set(RINGS[i]) & set(RINGS[j]))


def settlement_site_open(buildings, vertex):
    return buildings[vertex] is None and all(buildings[n] is None for n in NEIGHBORS[vertex])


@lru_cache(maxsize=4096)
def road_expansion_sites(buildings, roads, seat, edge):
    """List newly reachable settlement sites and extra roads needed beyond this edge."""
    connected = {vertex for n, road in enumerate(roads) if road == seat for vertex in EDGES[n]}
    ends = EDGES[edge]
    frontier = {v for v in ends if buildings[v] is None and v not in connected}
    visited = set(ends)
    sites = []
    for distance in range(4):
        following = set()
        for vertex in frontier:
            if settlement_site_open(buildings, vertex):
                sites.append((vertex, distance))
            for onward in INCIDENT[vertex]:
                if roads[onward] is not None:
                    continue
                destination = next(v for v in EDGES[onward] if v != vertex)
                if (destination not in visited and buildings[destination] is None
                        and destination not in connected):
                    following.add(destination)
        if not following:
            break
        visited.update(following)
        frontier = following
    return tuple(sites)


def coast_cycle():
    remaining = set(COAST)
    vertex = min(min(edge) for edge in remaining)
    cycle = []
    while remaining:
        edge = min(edge for edge in remaining if vertex in edge)
        cycle.append(edge)
        remaining.remove(edge)
        vertex = next(v for v in edge if v != vertex)
    return cycle


@dataclass(frozen=True)
class Board:
    resources: tuple
    numbers: tuple
    ports: tuple

    @classmethod
    def generate(cls, rng):
        resources = [r for r, count in enumerate((4, 3, 4, 4, 3))
                     for _ in range(count)] + [None]
        rng.shuffle(resources)
        tokens = [2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12]
        while True:
            rng.shuffle(tokens)
            sequence = iter(tokens)
            numbers = tuple(0 if r is None else next(sequence) for r in resources)
            if all(numbers[i] not in (6, 8) or numbers[j] not in (6, 8)
                   for i, j in TILE_NEIGHBORS):
                break
        coast = coast_cycle()
        kinds = list(range(5)) + [None]*4
        rng.shuffle(kinds)
        offset = rng.randrange(len(coast))
        ports = tuple((*coast[(offset+i*len(coast)//9) % len(coast)], kind)
                      for i, kind in enumerate(kinds))
        return cls(tuple(resources), numbers, ports)
