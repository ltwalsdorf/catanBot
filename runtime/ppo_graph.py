"""Message passing over Catan's resource tiles, intersections, and road segments."""
from functools import lru_cache

import torch
from torch import nn

from board import EDGES, POINTS, RESOURCES, TILES

TILE_CHANNELS = len(RESOURCES) + 4  # Resource or desert, dice number, pips, robber.
POINT_CHANNELS = 5  # Owner relative to the actor, and building level.
ROAD_CHANNELS = 4  # Owner relative to the actor.
PORT_CHANNELS = len(RESOURCES) + 1  # Resource-specific or generic port.
BOARD_SECTIONS = (len(TILES)*TILE_CHANNELS, len(POINTS)*POINT_CHANNELS,
                  len(EDGES)*ROAD_CHANNELS, len(EDGES)*PORT_CHANNELS)
NODE_COUNTS = (len(TILES), len(POINTS), len(EDGES))
ROAD_INDEX = {edge: i for i, edge in enumerate(EDGES)}
ACTION_OFFSETS = {"robber": 1, "settlement": 1 + len(TILES), "city": 1 + len(TILES),
                  "road": 1 + len(TILES) + len(POINTS)}


@lru_cache(maxsize=128)
def port_features(board):
    """Put each public port on the road segment joining its two intersections."""
    features = [0.0]*BOARD_SECTIONS[-1]
    for a, b, resource in board.ports:
        road = ROAD_INDEX[tuple(sorted((a, b)))]
        kind = len(RESOURCES) if resource is None else resource
        features[road*PORT_CHANNELS + kind] = 1.0
    return tuple(features)


def action_nodes(options):
    """Map spatial actions to graph nodes. Index zero supplies no spatial context."""
    offset = ACTION_OFFSETS.get(options[0].kind)
    if offset is None:
        return torch.zeros(len(options), dtype=torch.long)
    return torch.tensor([offset + action.args[0] for action in options], dtype=torch.long)


def adjacency_matrix():
    adjacency = torch.zeros(sum(NODE_COUNTS), sum(NODE_COUNTS))
    for tile, corners in enumerate(TILES):
        for point in corners:
            index = len(TILES) + point
            adjacency[tile, index] = adjacency[index, tile] = 1
    for road, endpoints in enumerate(EDGES, start=len(TILES) + len(POINTS)):
        for point in endpoints:
            index = len(TILES) + point
            adjacency[road, index] = adjacency[index, road] = 1
    return adjacency / adjacency.sum(dim=-1, keepdim=True)


class GraphEncoder(nn.Module):
    def __init__(self, prefix_size, global_size, output_width):
        super().__init__()
        width = 48
        self.board_start = prefix_size
        self.board_end = prefix_size + sum(BOARD_SECTIONS)
        self.register_buffer("adjacency", adjacency_matrix(), persistent=False)
        self.tiles = nn.Linear(TILE_CHANNELS, width)
        self.points = nn.Linear(POINT_CHANNELS, width)
        self.roads = nn.Linear(ROAD_CHANNELS + PORT_CHANNELS, width)
        self.messages = nn.ModuleList(nn.Linear(2*width, width) for _ in range(3))
        self.global_encoder = nn.Sequential(nn.Linear(global_size + len(NODE_COUNTS)*width, output_width),
                                            nn.Tanh(), nn.Linear(output_width, output_width), nn.Tanh())
        self.local_encoder = nn.Linear(width, output_width)

    def forward(self, state):
        tiles, points, roads, ports = state[..., self.board_start:self.board_end].split(BOARD_SECTIONS, dim=-1)
        tiles = self.tiles(tiles.unflatten(-1, (-1, TILE_CHANNELS)))
        points = self.points(points.unflatten(-1, (-1, POINT_CHANNELS)))
        roads = torch.cat((roads.unflatten(-1, (-1, ROAD_CHANNELS)),
                           ports.unflatten(-1, (-1, PORT_CHANNELS))), dim=-1)
        nodes = torch.cat((tiles, points, self.roads(roads)), dim=-2).tanh()
        for layer in self.messages:
            neighbors = self.adjacency @ nodes
            nodes = nodes + layer(torch.cat((nodes, neighbors), dim=-1)).tanh()
        pooled = [group.mean(dim=-2) for group in nodes.split(NODE_COUNTS, dim=-2)]
        summary = torch.cat((state[..., :self.board_start], state[..., self.board_end:], *pooled), dim=-1)
        locations = nn.functional.pad(self.local_encoder(nodes), (0, 0, 1, 0))
        return self.global_encoder(summary), locations
