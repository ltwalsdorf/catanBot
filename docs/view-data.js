/* catanBot benchmark history. Percent intervals, raw win counts. Keep distinct lineups/formats in separate groups. */
export const BENCHMARKS = [
  {
    "key": "strong-planning-winning-offer-55",
    "tab": "Strong mixed · Winning Offer 55",
    "title": "Strong mixed tournament",
    "format": "1 vs. 3 · held-out promotion",
    "description": "Every candidate and its matched control each faced Winning Offer 55, Graph imitation, Frozen planning on the same boards with four focal seats and six balanced opponent orders.",
    "trend": true,
    "points": [
      {
        "label": "Robust Evolution 70",
        "short": "Robust Evolution 70",
        "note": "+2.35 percentage points against the matched incumbent control (paired 95% CI +0.67 to +4.03). Separate mirror: 272/1,024 wins against three copies of Winning Offer 55.",
        "wins": 1314,
        "games": 3024,
        "interval": [
          41.75,
          45.16
        ],
        "source": "https://github.com/ltwalsdorf/catanBot/blob/6e03e73ffb621157887a25adedabcd7ddc8eda2a/experiments/challenger-70-robust-evolution.json",
        "boardStart": 8991000,
        "boards": 756,
        "control": {
          "label": "Winning Offer 55",
          "wins": 1243,
          "games": 3024,
          "interval": [
            39.73,
            42.48
          ]
        }
      }
    ],
    "ruleset": "classic-knight-preroll-v1",
    "selected": 0
  },
  {
    "key": "strong-planning-trade-defense-36",
    "tab": "Strong mixed · Trade Defense 36",
    "title": "Strong mixed tournament",
    "format": "1 vs. 3 · held-out promotion",
    "description": "Every candidate and its matched control each faced Trade Defense 36, Graph imitation, Frozen planning on the same boards with four focal seats and six balanced opponent orders.",
    "trend": true,
    "points": [
      {
        "label": "Winning Offer 55",
        "short": "Winning Offer 55",
        "note": "+3.27 percentage points against the matched incumbent control (paired 95% CI +2.61 to +3.94). Separate mirror: 285/1,024 wins against three copies of Trade Defense 36.",
        "wins": 1287,
        "games": 3024,
        "interval": [
          41.1,
          44.02
        ],
        "source": "https://github.com/ltwalsdorf/catanBot/blob/de167f441bf6cc2fb02f46747f5971b79f1dc63a/experiments/challenger-55-winning-offer.json",
        "boardStart": 7491000,
        "boards": 756,
        "control": {
          "label": "Trade Defense 36",
          "wins": 1188,
          "games": 3024,
          "interval": [
            37.91,
            40.67
          ]
        }
      }
    ],
    "ruleset": "classic-knight-preroll-v1",
    "selected": 0
  },
  {
    "key": "strong-planning-trade-premium-31",
    "tab": "Strong mixed · Trade Premium 31",
    "title": "Strong mixed tournament",
    "format": "1 vs. 3 · held-out promotion",
    "description": "Every candidate and its matched control each faced Trade Premium 31, Graph imitation, Frozen planning on the same boards with four focal seats and six balanced opponent orders.",
    "trend": true,
    "points": [
      {
        "label": "Trade Defense 36",
        "short": "Trade Defense 36",
        "note": "+5.36 percentage points against the matched incumbent control (paired 95% CI +3.84 to +6.87). Separate mirror: 359/1,024 wins against three copies of Trade Premium 31.",
        "wins": 1432,
        "games": 3024,
        "interval": [
          45.72,
          48.99
        ],
        "source": "https://github.com/ltwalsdorf/catanBot/blob/c662bee1dd8cb2af411895d5643670f929849a4e/experiments/challenger-36-trade-defense.json",
        "boardStart": 5591000,
        "boards": 756,
        "control": {
          "label": "Trade Premium 31",
          "wins": 1270,
          "games": 3024,
          "interval": [
            40.56,
            43.44
          ]
        }
      }
    ],
    "ruleset": "classic-knight-preroll-v1",
    "selected": 0
  },
  {
    "key": "strong-planning-monopoly-22",
    "tab": "Strong mixed · Monopoly 22",
    "title": "Strong mixed tournament",
    "format": "1 vs. 3 · held-out promotion",
    "description": "Every candidate and its matched control each faced Monopoly 22, Graph imitation, Frozen planning on the same boards with four focal seats and six balanced opponent orders.",
    "trend": true,
    "points": [
      {
        "label": "Trade Premium 31",
        "short": "Trade Premium 31",
        "note": "+16.60 percentage points against the matched incumbent control (paired 95% CI +14.60 to +18.60). Separate mirror: 407/1,024 wins against three copies of Monopoly 22.",
        "wins": 1559,
        "games": 3024,
        "interval": [
          49.82,
          53.29
        ],
        "source": "https://github.com/ltwalsdorf/catanBot/blob/42bb688ef94ea10bba83fa865a848ebfe9fa1c20/experiments/challenger-31-trade-premium.json",
        "boardStart": 5091000,
        "boards": 756,
        "control": {
          "label": "Monopoly 22",
          "wins": 1057,
          "games": 3024,
          "interval": [
            33.55,
            36.36
          ]
        }
      }
    ],
    "selected": 0,
    "ruleset": "classic-knight-preroll-v1"
  },
  {
    "key": "strong-planning-counteroffer-20",
    "tab": "Strong mixed · Counteroffer 20",
    "title": "Strong mixed tournament",
    "format": "1 vs. 3 · held-out promotion",
    "description": "Every candidate and its matched control each faced Counteroffer 20, Graph imitation, Frozen planning on the same boards with four focal seats and six balanced opponent orders.",
    "trend": true,
    "points": [
      {
        "label": "Monopoly 22",
        "short": "Monopoly 22",
        "note": "+2.28 percentage points against the matched incumbent control (paired 95% CI +1.20 to +3.37). Separate mirror: 273/1,024 wins against three copies of Counteroffer 20.",
        "wins": 1064,
        "games": 3024,
        "interval": [
          33.69,
          36.68
        ],
        "source": "https://github.com/ltwalsdorf/catanBot/blob/95520ef93c5ce179186579e727fd9e84e1565ad7/experiments/challenger-22-monopoly.json",
        "boardStart": 4191000,
        "boards": 756,
        "control": {
          "label": "Counteroffer 20",
          "wins": 995,
          "games": 3024,
          "interval": [
            31.55,
            34.25
          ]
        }
      }
    ],
    "selected": 0
  },
  {
    "key": "strong-planning-snake-cards-12",
    "tab": "Strong mixed · Card Timing 12",
    "title": "Strong mixed tournament",
    "format": "1 vs. 3 · held-out promotion",
    "description": "Every candidate and its matched control each faced Card Timing 12, Graph imitation, Frozen planning on the same boards with four focal seats and six balanced opponent orders.",
    "trend": true,
    "points": [
      {
        "label": "Counteroffer 20",
        "short": "Counteroffer 20",
        "note": "+2.51 percentage points against the matched incumbent control (paired 95% CI +0.70 to +4.33). Separate mirror: 292/1,024 wins against three copies of Card Timing 12.",
        "wins": 1062,
        "games": 3024,
        "interval": [
          33.57,
          36.66
        ],
        "source": "https://github.com/ltwalsdorf/catanBot/blob/fb1c0df5d7804fb8a3cc55e6ee9a23ef4494e498/experiments/challenger-20-counteroffer.json",
        "boardStart": 3991000,
        "boards": 756,
        "control": {
          "label": "Card Timing 12",
          "wins": 986,
          "games": 3024,
          "interval": [
            31.21,
            34.01
          ]
        }
      }
    ],
    "selected": 0
  },
  {
    "key": "strong-planning-snake-11",
    "tab": "Strong mixed · Snake Draft 11",
    "title": "Strong mixed tournament",
    "format": "1 vs. 3 · held-out promotion",
    "description": "Every candidate and its matched control each faced Snake Draft 11, Graph imitation, Frozen planning on the same boards with four focal seats and six balanced opponent orders.",
    "trend": true,
    "points": [
      {
        "label": "Card Timing 12",
        "short": "Card Timing 12",
        "note": "+2.35 percentage points against the matched incumbent control (paired 95% CI +0.80 to +3.90). Separate mirror: 282/1,024 wins against three copies of Snake Draft 11.",
        "wins": 1048,
        "games": 3024,
        "interval": [
          33.04,
          36.27
        ],
        "source": "https://github.com/ltwalsdorf/catanBot/blob/c1a065d79c00a6bb829c54afd5c19a3264c03733/experiments/challenger-12-snake-cards.json",
        "boardStart": 3191000,
        "boards": 756,
        "control": {
          "label": "Snake Draft 11",
          "wins": 977,
          "games": 3024,
          "interval": [
            30.88,
            33.74
          ]
        }
      }
    ],
    "selected": 0
  },
  {
    "key": "strong-planning-outcome-01",
    "tab": "Strong mixed · Outcome Planning 01",
    "title": "Strong mixed tournament",
    "format": "1 vs. 3 · held-out promotion",
    "description": "Every candidate and its matched control each faced Outcome Planning 01, Graph imitation, Frozen planning on the same boards with four focal seats and six balanced opponent orders.",
    "trend": true,
    "points": [
      {
        "label": "Snake Draft 11",
        "short": "Snake Draft 11",
        "note": "+3.60 percentage points against the matched incumbent control (paired 95% CI +2.04 to +5.17). Separate mirror: 284/1,024 wins against three copies of Outcome Planning 01.",
        "wins": 1022,
        "games": 3024,
        "interval": [
          32.18,
          35.41
        ],
        "source": "https://github.com/ltwalsdorf/catanBot/blob/62cdebf3688f4dd38dc45031bae8f665441e081b/experiments/challenger-11-snake.json",
        "boardStart": 3091000,
        "boards": 756,
        "control": {
          "label": "Outcome Planning 01",
          "wins": 913,
          "games": 3024,
          "interval": [
            28.76,
            31.62
          ]
        }
      }
    ],
    "selected": 0
  },
  {
    "key": "mixed",
    "tab": "Mixed tournament · 1 vs. 3",
    "title": "Mixed tournament",
    "format": "1 vs. 3 · promotion",
    "description": "Each candidate played against a scripted bot, an expansion-focused bot and a development-focused bot. Frozen planning faced the same opponents on each matched board panel.",
    "trend": true,
    "selected": 3,
    "points": [
      {
        "label": "Graph imitation",
        "short": "Graph",
        "note": "Graph policy learns local relationships across tiles, intersections and roads. Frozen planning won more often on this same panel.",
        "wins": 1420,
        "games": 3024,
        "interval": [
          45.18,
          48.74
        ],
        "source": "checkpoints/graph-imitation-promotion-vs-tournament-1v3-batch12.json",
        "boardStart": 1820000,
        "boards": 756,
        "control": {
          "label": "Frozen planning control",
          "wins": 1531,
          "games": 3024,
          "interval": [
            49.01,
            52.25
          ]
        }
      },
      {
        "label": "Graph + settlement road override",
        "short": "Road override",
        "note": "The override scored two more wins than unmodified graph on these boards: +0.07 percentage points, paired 95% CI −1.17 to +1.30. The graph without the override won 1,368 of 3,024 games.",
        "wins": 1370,
        "games": 3024,
        "interval": [
          43.52,
          47.09
        ],
        "source": "checkpoints/graph-imitation-settlement-road-override-promotion-vs-tournament-1v3-batch12.json",
        "boardStart": 1832000,
        "boards": 756,
        "control": {
          "label": "Frozen planning control",
          "wins": 1477,
          "games": 3024,
          "interval": [
            47.22,
            50.46
          ]
        }
      },
      {
        "label": "Graph + strategy reranker",
        "short": "Strategy rerank",
        "note": "The reranker was not promoted. On these same boards, unmodified graph won 1,346 of 3,024 games (44.51%). The reranker trailed it by 36.14 percentage points (paired 95% CI −38.12 to −34.17).",
        "wins": 253,
        "games": 3024,
        "interval": [
          7.36,
          9.37
        ],
        "source": "checkpoints/graph-strategy-tournament.json",
        "boardStart": 1850000,
        "boards": 756,
        "control": {
          "label": "Frozen planning control",
          "wins": 1528,
          "games": 3024,
          "interval": [
            48.92,
            52.14
          ]
        }
      },
      {
        "label": "Outcome Planning 01",
        "short": "Outcome 01",
        "note": "Released after matched held-out evaluation: +8.50 percentage points vs frozen planning (paired 95% CI +6.28 to +10.71). Also won 355/1,024 games in the separate test against three frozen planning bots.",
        "wins": 1756,
        "games": 3024,
        "interval": [
          56.31,
          59.83
        ],
        "source": "https://github.com/ltwalsdorf/catanBot/blob/59c508f4df0d131df7aa4ac4b7739847bf551d4a/experiments/planning-outcome-01.json",
        "boardStart": 2091000,
        "boards": 756,
        "control": {
          "label": "Frozen planning",
          "wins": 1499,
          "games": 3024,
          "interval": [
            47.94,
            51.2
          ]
        }
      }
    ]
  },
  {
    "key": "planning-promotion",
    "tab": "Frozen planning · 1 vs. 3 · large panels",
    "title": "Frozen planning",
    "format": "1 vs. 3 · larger held-out panels",
    "description": "Each model plays alone against three identical copies of frozen planning. The dashed line marks the 25% equal-strength reference. Panels use different board samples; compare exact model changes only within a matched panel.",
    "reference": 25,
    "trend": true,
    "selected": 3,
    "visualMax": 40,
    "points": [
      {
        "label": "Neuroevolution mutation 1",
        "short": "Mutation 1",
        "note": "Best mutation from the exploratory screen. Paired gain was +0.03 points against its parent (95% CI −0.83 to +0.90).",
        "wins": 629,
        "games": 3024,
        "interval": [
          19.39,
          22.21
        ],
        "source": "checkpoints/neuroevolution-01/confirmation.json",
        "boardStart": 1510000,
        "boards": 756,
        "control": {
          "label": "Opening imitation (control)",
          "wins": 628,
          "games": 3024,
          "interval": [
            19.37,
            22.16
          ]
        }
      },
      {
        "label": "Evolution strategies round 1",
        "short": "ES round 1",
        "note": "Selected after tying round 2 in the screen. Paired gain was −0.10 points (95% CI −0.60 to +0.40).",
        "wins": 614,
        "games": 3024,
        "interval": [
          18.91,
          21.7
        ],
        "source": "checkpoints/evolution-strategies-01/confirmation.json",
        "boardStart": 1620000,
        "boards": 756,
        "control": {
          "label": "Opening imitation (control)",
          "wins": 617,
          "games": 3024,
          "interval": [
            18.99,
            21.82
          ]
        }
      },
      {
        "label": "Mutation tournament final",
        "short": "Tournament final",
        "note": "After ten same-generation tournaments, the final model lost to opening imitation on the independent fixed panel (paired change −2.40 points, 95% CI −4.40 to −0.40).",
        "wins": 198,
        "games": 1000,
        "interval": [
          17.48,
          22.12
        ],
        "source": "checkpoints/tournament-evolution-01/final.json",
        "boardStart": 1720000,
        "boards": 250,
        "control": {
          "label": "Opening imitation (control)",
          "wins": 222,
          "games": 1000,
          "interval": [
            19.77,
            24.63
          ]
        }
      },
      {
        "label": "Graph imitation",
        "short": "Graph imitation",
        "note": "On this matched panel, graph imitation improved on the fully connected opening checkpoint by +2.18 points (paired 95% CI +0.27 to +4.10).",
        "wins": 717,
        "games": 3024,
        "interval": [
          22.28,
          25.14
        ],
        "source": "checkpoints/graph-imitation-promotion-vs-planning-1v3-batch12.json",
        "boardStart": 1810000,
        "boards": 756,
        "control": {
          "label": "Opening imitation (control)",
          "wins": 651,
          "games": 3024,
          "interval": [
            20.14,
            22.91
          ]
        }
      }
    ]
  },
  {
    "key": "planning-screens",
    "tab": "Frozen planning · 1 vs. 3 · screens",
    "title": "Frozen planning screens",
    "format": "1 vs. 3 · 100-board screens",
    "description": "Each model plays alone against three identical copies of frozen planning. The dashed line marks the 25% equal-strength reference. Independent exploratory panels are grouped by experiment, not joined into a single learning curve.",
    "reference": 25,
    "trend": false,
    "selected": 11,
    "visualMax": 36,
    "points": [
      {
        "label": "Opponent hand probabilities",
        "short": "Hand odds",
        "note": "No clear gain over the opening model.",
        "wins": 80,
        "games": 400,
        "interval": [
          16.45,
          23.55
        ],
        "source": "checkpoints/imitation-opponent-beliefs-screen-vs-planning-1v3-batch12.json",
        "boardStart": 1100000,
        "boards": 100,
        "control": {
          "label": "Opening imitation (control)",
          "wins": 84,
          "games": 400,
          "interval": [
            17.68,
            24.32
          ]
        }
      },
      {
        "label": "Opening PPO fine-tune",
        "short": "Opening PPO",
        "note": "Four PPO updates against planning. No clear gain over its opening imitation parent.",
        "wins": 92,
        "games": 400,
        "interval": [
          19.47,
          26.53
        ],
        "source": "checkpoints/ppo-opening-vs-planning-screen-vs-planning-1v3-batch12.json",
        "boardStart": 1401000,
        "boards": 100,
        "control": {
          "label": "Opening imitation (control)",
          "wins": 93,
          "games": 400,
          "interval": [
            19.42,
            27.08
          ]
        }
      },
      {
        "label": "Neuroevolution mutation 1",
        "short": "Mutation 1",
        "note": "Random weight mutation at 2.5% scale. Compared against the unmodified opening imitation checkpoint.",
        "wins": 96,
        "games": 400,
        "interval": [
          20.25,
          27.75
        ],
        "source": "checkpoints/neuroevolution-01/screen.json",
        "boardStart": 1500000,
        "boards": 100,
        "control": {
          "label": "Opening imitation (control)",
          "wins": 90,
          "games": 400,
          "interval": [
            18.85,
            26.15
          ]
        }
      },
      {
        "label": "Neuroevolution mutation 2",
        "short": "Mutation 2",
        "note": "Random weight mutation at 2.5% scale. Compared against the unmodified opening imitation checkpoint.",
        "wins": 90,
        "games": 400,
        "interval": [
          18.72,
          26.28
        ],
        "source": "checkpoints/neuroevolution-01/screen.json",
        "boardStart": 1500000,
        "boards": 100,
        "control": {
          "label": "Opening imitation (control)",
          "wins": 90,
          "games": 400,
          "interval": [
            18.85,
            26.15
          ]
        }
      },
      {
        "label": "Neuroevolution mutation 3",
        "short": "Mutation 3",
        "note": "Random weight mutation at 5% scale. Compared against the unmodified opening imitation checkpoint.",
        "wins": 90,
        "games": 400,
        "interval": [
          18.85,
          26.15
        ],
        "source": "checkpoints/neuroevolution-01/screen.json",
        "boardStart": 1500000,
        "boards": 100,
        "control": {
          "label": "Opening imitation (control)",
          "wins": 90,
          "games": 400,
          "interval": [
            18.85,
            26.15
          ]
        }
      },
      {
        "label": "Neuroevolution mutation 4",
        "short": "Mutation 4",
        "note": "Random weight mutation at 5% scale. Compared against the unmodified opening imitation checkpoint.",
        "wins": 92,
        "games": 400,
        "interval": [
          19.4,
          26.6
        ],
        "source": "checkpoints/neuroevolution-01/screen.json",
        "boardStart": 1500000,
        "boards": 100,
        "control": {
          "label": "Opening imitation (control)",
          "wins": 90,
          "games": 400,
          "interval": [
            18.85,
            26.15
          ]
        }
      },
      {
        "label": "Neuroevolution mutation 5",
        "short": "Mutation 5",
        "note": "Random weight mutation at 10% scale. Compared against the unmodified opening imitation checkpoint.",
        "wins": 89,
        "games": 400,
        "interval": [
          18.2,
          26.3
        ],
        "source": "checkpoints/neuroevolution-01/screen.json",
        "boardStart": 1500000,
        "boards": 100,
        "control": {
          "label": "Opening imitation (control)",
          "wins": 90,
          "games": 400,
          "interval": [
            18.85,
            26.15
          ]
        }
      },
      {
        "label": "Neuroevolution mutation 6",
        "short": "Mutation 6",
        "note": "Random weight mutation at 10% scale. Compared against the unmodified opening imitation checkpoint.",
        "wins": 73,
        "games": 400,
        "interval": [
          14.32,
          22.18
        ],
        "source": "checkpoints/neuroevolution-01/screen.json",
        "boardStart": 1500000,
        "boards": 100,
        "control": {
          "label": "Opening imitation (control)",
          "wins": 90,
          "games": 400,
          "interval": [
            18.85,
            26.15
          ]
        }
      },
      {
        "label": "Evolution strategies round 1",
        "short": "ES 1",
        "note": "Each round starts with the prior checkpoint. Opening imitation is the unchanged matched control across the three screen candidates.",
        "wins": 81,
        "games": 400,
        "interval": [
          16.39,
          24.11
        ],
        "source": "checkpoints/evolution-strategies-01/screen.json",
        "boardStart": 1610000,
        "boards": 100,
        "control": {
          "label": "Opening imitation (control)",
          "wins": 79,
          "games": 400,
          "interval": [
            15.85,
            23.65
          ]
        }
      },
      {
        "label": "Evolution strategies round 2",
        "short": "ES 2",
        "note": "Each round starts with the prior checkpoint. Opening imitation is the unchanged matched control across the three screen candidates.",
        "wins": 81,
        "games": 400,
        "interval": [
          16.45,
          24.05
        ],
        "source": "checkpoints/evolution-strategies-01/screen.json",
        "boardStart": 1610000,
        "boards": 100,
        "control": {
          "label": "Opening imitation (control)",
          "wins": 79,
          "games": 400,
          "interval": [
            15.85,
            23.65
          ]
        }
      },
      {
        "label": "Evolution strategies round 3",
        "short": "ES 3",
        "note": "Each round starts with the prior checkpoint. Opening imitation is the unchanged matched control across the three screen candidates.",
        "wins": 79,
        "games": 400,
        "interval": [
          16.18,
          23.32
        ],
        "source": "checkpoints/evolution-strategies-01/screen.json",
        "boardStart": 1610000,
        "boards": 100,
        "control": {
          "label": "Opening imitation (control)",
          "wins": 79,
          "games": 400,
          "interval": [
            15.85,
            23.65
          ]
        }
      },
      {
        "label": "Graph PPO pilot",
        "short": "Graph PPO",
        "note": "Eight PPO updates. Its 24.50% win rate tied the original graph on all 400 matched games overall.",
        "wins": 98,
        "games": 400,
        "interval": [
          20.44,
          28.56
        ],
        "source": "checkpoints/graph-ppo-pilot/screen.json",
        "boardStart": 1910000,
        "boards": 100,
        "control": {
          "label": "Graph imitation (control)",
          "wins": 98,
          "games": 400,
          "interval": [
            20.44,
            28.56
          ]
        }
      }
    ]
  },
  {
    "key": "planning",
    "tab": "Frozen planning · 2 vs. 2",
    "title": "Frozen planning bot",
    "format": "Two vs. two",
    "reference": 50,
    "max": 60,
    "trend": true,
    "selected": 5,
    "points": [
      {
        "label": "Cold PPO",
        "short": "Cold PPO",
        "wins": 0,
        "games": 12,
        "note": "Two PPO updates from random initialization. This was a pipeline smoke test.",
        "interval": null
      },
      {
        "label": "Original imitation",
        "short": "Imitation",
        "wins": 60,
        "games": 3024,
        "note": "Imitated the road-aware weighted bot on 32,075 expert decisions. Shown here on the larger evaluation panel.",
        "interval": [
          1.45,
          2.51
        ]
      },
      {
        "label": "PPO fine-tune",
        "short": "PPO tune",
        "wins": 1,
        "games": 72,
        "note": "Started from the original imitation checkpoint and fine-tuned for four PPO updates.",
        "interval": null
      },
      {
        "label": "Trade features",
        "short": "Trade",
        "wins": 503,
        "games": 3024,
        "note": "Added the build value of exchanges and the estimated chance that the other player can fulfill an offer.",
        "interval": [
          15.25,
          18.02
        ]
      },
      {
        "label": "Road planning",
        "short": "Roads",
        "wins": 921,
        "games": 3024,
        "note": "Added the settlement sites each road opens and how it affects Longest Road.",
        "interval": [
          28.74,
          32.18
        ]
      },
      {
        "label": "Opening settlements",
        "short": "Opening",
        "wins": 1375,
        "games": 3024,
        "note": "Added production by resource, complementary openings, starting cards, and room to expand. This is the retained checkpoint.",
        "interval": [
          43.64,
          47.3
        ]
      },
      {
        "label": "Opponent hand probabilities",
        "short": "Hand odds",
        "wins": 1312,
        "games": 3024,
        "note": "Added build affordability and expected steal value. The direct comparison and later screen showed no clear overall gain.",
        "interval": [
          41.64,
          45.13
        ]
      }
    ],
    "description": "Two copies of the evaluated policy faced two copies of this weighted bot. Later benchmarks used 3,024 games per point on separate seed panels. Tests used separate seeds; the line shows iteration order, not a matched comparison."
  },
  {
    "key": "road",
    "tab": "Road-aware · 2 vs. 2",
    "title": "Road-aware weighted bot",
    "format": "Two vs. two",
    "reference": 50,
    "max": 60,
    "trend": true,
    "selected": 5,
    "points": [
      {
        "label": "Cold PPO",
        "short": "Cold PPO",
        "wins": 0,
        "games": 12,
        "note": "Two PPO updates from random initialization. This was a pipeline smoke test.",
        "interval": null
      },
      {
        "label": "Original imitation",
        "short": "Imitation",
        "wins": 49,
        "games": 3024,
        "note": "Imitated the road-aware weighted bot on 32,075 expert decisions. Shown here on the larger evaluation panel.",
        "interval": [
          1.18,
          2.06
        ]
      },
      {
        "label": "PPO fine-tune",
        "short": "PPO tune",
        "wins": 1,
        "games": 72,
        "note": "Started from the original imitation checkpoint and fine-tuned for four PPO updates.",
        "interval": null
      },
      {
        "label": "Trade features",
        "short": "Trade",
        "wins": 435,
        "games": 3024,
        "note": "Added the build value of exchanges and the estimated chance that the other player can fulfill an offer.",
        "interval": [
          13.04,
          15.73
        ]
      },
      {
        "label": "Road planning",
        "short": "Roads",
        "wins": 808,
        "games": 3024,
        "note": "Added the settlement sites each road opens and how it affects Longest Road.",
        "interval": [
          25,
          28.44
        ]
      },
      {
        "label": "Opening settlements",
        "short": "Opening",
        "wins": 1171,
        "games": 3024,
        "note": "Added production by resource, complementary openings, starting cards, and room to expand. This is the retained checkpoint.",
        "interval": [
          37.07,
          40.38
        ]
      },
      {
        "label": "Opponent hand probabilities",
        "short": "Hand odds",
        "wins": 1227,
        "games": 3024,
        "note": "Added build affordability and expected steal value. The direct comparison and later screen showed no clear overall gain.",
        "interval": [
          38.86,
          42.29
        ]
      }
    ],
    "description": "Two copies of the evaluated policy faced two copies of this weighted bot. Later benchmarks used 3,024 games per point on separate seed panels. Tests used separate seeds; the line shows iteration order, not a matched comparison."
  },
  {
    "key": "neural",
    "tab": "Neural head-to-head",
    "title": "Neural checkpoint matchups",
    "format": "Two vs. two",
    "reference": 50,
    "max": 100,
    "trend": false,
    "selected": 3,
    "description": "Each bar compares a challenger with the named earlier neural checkpoint. The opponents vary across these matchups.",
    "points": [
      {
        "label": "PPO fine-tune vs. original imitation",
        "short": "PPO tune",
        "wins": 39,
        "games": 72,
        "note": "Small direct evaluation after fine-tuning the imitation model.",
        "interval": null
      },
      {
        "label": "Trade features vs. original imitation",
        "short": "Trade",
        "wins": 2593,
        "games": 3024,
        "note": "Early trade features recovered much of the gap.",
        "interval": [
          84.45,
          87.05
        ]
      },
      {
        "label": "Road planning vs. trade features",
        "short": "Roads",
        "wins": 2047,
        "games": 3024,
        "note": "Road features improved the route and expansion decisions.",
        "interval": [
          65.97,
          69.41
        ]
      },
      {
        "label": "Opening settlements vs. road planning",
        "short": "Opening",
        "wins": 1942,
        "games": 3024,
        "note": "Opening placement improved with resource-specific board inputs.",
        "interval": [
          62.41,
          66.03
        ]
      },
      {
        "label": "Opponent hand probabilities vs. opening settlements",
        "short": "Hand odds",
        "wins": 1539,
        "games": 3024,
        "note": "The interval includes the 50% break-even line.",
        "interval": [
          49.21,
          52.57
        ]
      }
    ]
  },
  {
    "key": "weighted",
    "tab": "Weighted head-to-head",
    "title": "Weighted bot experiments",
    "format": "Two vs. two",
    "reference": 50,
    "max": 70,
    "trend": false,
    "selected": 0,
    "description": "Direct comparisons from the weighted baseline stage. Each bar identifies its own opponent or control.",
    "points": [
      {
        "label": "Planning vs. original weights",
        "short": "Planning",
        "wins": 804,
        "games": 1440,
        "note": "Road and trade planning beat the original weights. This became the frozen planning bot.",
        "interval": [
          53.4,
          58.3
        ]
      },
      {
        "label": "With hand estimates vs. without",
        "short": "Tracker",
        "wins": 72,
        "games": 144,
        "note": "Same planning policy on both sides, with hand estimates enabled on one side.",
        "interval": null
      },
      {
        "label": "Hand-aware robber vs. frozen planning",
        "short": "Robber",
        "wins": 733,
        "games": 1440,
        "note": "Larger confirmation run for hand-aware robber scoring.",
        "interval": [
          48.6,
          53.2
        ]
      },
      {
        "label": "Longest Road scoring vs. frozen planning",
        "short": "Road award",
        "wins": 397,
        "games": 720,
        "note": "Road award scoring improved the weighted bot.",
        "interval": [
          52.3,
          57.9
        ]
      },
      {
        "label": "Largest Army scoring vs. frozen planning",
        "short": "Army",
        "wins": 362,
        "games": 720,
        "note": "The interval includes the 50% break-even line.",
        "interval": [
          48.1,
          52.4
        ]
      }
    ]
  },
  {
    "key": "panel",
    "tab": "Early weight tuning",
    "title": "Fixed opponent panel",
    "format": "One vs. three fixed opponents",
    "reference": null,
    "max": 60,
    "trend": false,
    "selected": 1,
    "description": "Two early held-out panels combined, with the same three scripted opponents for each configuration.",
    "points": [
      {
        "label": "Original weighted bot",
        "short": "Original",
        "wins": 199,
        "games": 480,
        "note": "Combined result across two held-out seed panels.",
        "interval": null
      },
      {
        "label": "Early tuned weights",
        "short": "Tuned",
        "wins": 198,
        "games": 480,
        "note": "Weight tuning won one fewer game across the combined panels.",
        "interval": null
      },
      {
        "label": "Tuned weights without hand estimates",
        "short": "No tracker",
        "wins": 187,
        "games": 480,
        "note": "Ablation using the same tuned weights and opponents.",
        "interval": null
      }
    ]
  }
];
