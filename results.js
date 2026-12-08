const RESULTS = [
  {
    "key": "evolution-rounds",
    "tab": "Evolution rounds",
    "title": "Evolution strategy rounds",
    "format": "One vs. three",
    "reference": 25,
    "max": 40,
    "trend": true,
    "selected": 1,
    "points": [
      {
        "label": "Opening checkpoint (original)",
        "short": "Original",
        "wins": 79,
        "games": 400,
        "note": "The opening checkpoint before the three updates.",
        "interval": [
          15.85,
          23.65
        ]
      },
      {
        "label": "Round 1",
        "short": "R1",
        "wins": 81,
        "games": 400,
        "note": "Update 1 followed 3,072 training games. Paired change vs. the original +0.50 pp, with a 95% interval of -1.05 to +2.05 pp. Selected for the fresh-board confirmation.",
        "interval": [
          16.39,
          24.11
        ]
      },
      {
        "label": "Round 2",
        "short": "R2",
        "wins": 81,
        "games": 400,
        "note": "Update 2 followed 3,072 training games. Paired change vs. the original +0.50 pp, with a 95% interval of -1.34 to +2.34 pp.",
        "interval": [
          16.45,
          24.05
        ]
      },
      {
        "label": "Round 3",
        "short": "R3",
        "wins": 79,
        "games": 400,
        "note": "Update 3 followed 3,072 training games. Paired change vs. the original +0.00 pp, with a 95% interval of -2.51 to +2.51 pp.",
        "interval": [
          16.18,
          23.32
        ]
      }
    ],
    "description": "The original and all three evolved checkpoints each played 400 held-out games against three frozen planning bots, rotating all four seats on the same 100 boards."
  },
  {
    "key": "evolution-confirmation",
    "tab": "Evolution confirmation",
    "title": "Round 1 vs. frozen planning",
    "format": "One vs. three",
    "reference": 25,
    "max": 40,
    "trend": false,
    "selected": 1,
    "control": 0,
    "description": "Round 1 and the original each played 3,024 games against three frozen planning bots on fresh boards, rotating through all four seats.",
    "points": [
      {
        "label": "Opening checkpoint (original)",
        "short": "Original",
        "wins": 617,
        "games": 3024,
        "note": "The original policy evaluated on the same fresh boards.",
        "interval": [
          18.99,
          21.82
        ]
      },
      {
        "label": "Round 1",
        "short": "R1",
        "wins": 614,
        "games": 3024,
        "note": "Paired change vs. the original -0.10 pp, with a 95% interval of -0.60 to +0.40 pp. The opening checkpoint remains the reference.",
        "interval": [
          18.91,
          21.7
        ]
      }
    ]
  },
  {
    "key": "mutations",
    "tab": "Mutations",
    "title": "Neural network mutations",
    "format": "One vs. three",
    "reference": 25,
    "max": 40,
    "trend": false,
    "selected": 1,
    "control": 0,
    "points": [
      {
        "label": "Opening checkpoint (parent)",
        "short": "Parent",
        "wins": 90,
        "games": 400,
        "note": "Unmutated checkpoint used as the control for all six variants.",
        "interval": [
          18.85,
          26.15
        ]
      },
      {
        "label": "Mutation 1",
        "short": "M1",
        "wins": 96,
        "games": 400,
        "note": "Gaussian noise at 2.5% of each policy tensor's RMS weight. Paired change +1.50 pp, with a 95% interval of -0.57 to +3.57 pp. Selected for confirmation on fresh boards.",
        "interval": [
          20.25,
          27.75
        ]
      },
      {
        "label": "Mutation 2",
        "short": "M2",
        "wins": 90,
        "games": 400,
        "note": "Gaussian noise at 2.5% of each policy tensor's RMS weight. Paired change +0.00 pp, with a 95% interval of -1.97 to +1.97 pp.",
        "interval": [
          18.72,
          26.28
        ]
      },
      {
        "label": "Mutation 3",
        "short": "M3",
        "wins": 90,
        "games": 400,
        "note": "Gaussian noise at 5.0% of each policy tensor's RMS weight. Paired change +0.00 pp, with a 95% interval of -2.95 to +2.95 pp.",
        "interval": [
          18.85,
          26.15
        ]
      },
      {
        "label": "Mutation 4",
        "short": "M4",
        "wins": 92,
        "games": 400,
        "note": "Gaussian noise at 5.0% of each policy tensor's RMS weight. Paired change +0.50 pp, with a 95% interval of -2.61 to +3.61 pp.",
        "interval": [
          19.4,
          26.6
        ]
      },
      {
        "label": "Mutation 5",
        "short": "M5",
        "wins": 89,
        "games": 400,
        "note": "Gaussian noise at 10.0% of each policy tensor's RMS weight. Paired change -0.25 pp, with a 95% interval of -3.40 to +2.90 pp.",
        "interval": [
          18.2,
          26.3
        ]
      },
      {
        "label": "Mutation 6",
        "short": "M6",
        "wins": 73,
        "games": 400,
        "note": "Gaussian noise at 10.0% of each policy tensor's RMS weight. Paired change -4.25 pp, with a 95% interval of -7.67 to -0.83 pp.",
        "interval": [
          14.32,
          22.18
        ]
      }
    ],
    "description": "Six variants and their unmutated parent each played 400 games against three frozen planning bots, using the same 100 boards in all four seats."
  },
  {
    "key": "mutation-confirmation",
    "tab": "Mutation confirmation",
    "title": "Mutation 1 confirmation",
    "format": "One vs. three",
    "reference": 25,
    "max": 40,
    "trend": false,
    "selected": 1,
    "control": 0,
    "description": "The highest-scoring screened variant and its parent each played 3,024 games against three frozen planning bots on fresh boards.",
    "points": [
      {
        "label": "Opening checkpoint (parent)",
        "short": "Parent",
        "wins": 628,
        "games": 3024,
        "note": "Unmutated checkpoint evaluated on the same fresh boards.",
        "interval": [
          19.37,
          22.16
        ]
      },
      {
        "label": "Mutation 1",
        "short": "M1",
        "wins": 629,
        "games": 3024,
        "note": "Paired change +0.03 pp, with a 95% interval of -0.83 to +0.90 pp. The opening checkpoint remains the reference.",
        "interval": [
          19.39,
          22.21
        ]
      }
    ]
  },
  {
    "key": "planning",
    "tab": "Frozen planning",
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
    "description": "Two copies of the evaluated policy faced two copies of this weighted bot. Later benchmarks used 3,024 games per point on separate seed panels."
  },
  {
    "key": "road",
    "tab": "Road-aware",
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
          25.0,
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
    "description": "Two copies of the evaluated policy faced two copies of this weighted bot. Later benchmarks used 3,024 games per point on separate seed panels."
  },
  {
    "key": "screen",
    "tab": "One vs. three",
    "title": "Frozen planning screen",
    "format": "One vs. three",
    "reference": 25,
    "max": 40,
    "trend": true,
    "selected": 1,
    "description": "Each checkpoint played solo against three frozen planning bots. Both faced the same 100 boards from all four seats.",
    "points": [
      {
        "label": "Opening settlements",
        "short": "Opening",
        "wins": 84,
        "games": 400,
        "note": "The retained checkpoint won 84 of 400 games.",
        "interval": [
          17.68,
          24.32
        ]
      },
      {
        "label": "Opponent hand probabilities",
        "short": "Hand odds",
        "wins": 80,
        "games": 400,
        "note": "The paired win-share change was -1.0 percentage point, with a 95% interval of -5.5 to +3.5 points. The promotion run was skipped.",
        "interval": [
          16.45,
          23.55
        ]
      }
    ]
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
