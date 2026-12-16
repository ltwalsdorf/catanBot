import json
from pathlib import Path
from random import Random
from unittest import TestCase

from board import Board
from planning_board_router import ARCH,geometry,policy
from run import Bot,simulate
from train_board_router import MEMBER,select


class BoardRouterTest(TestCase):
    def test_observation_proxy_matches_both_members_in_full_games(self):
        champion=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        pilot=json.loads(Path(MEMBER).read_text())["diagnostic_candidate"]
        for direction,index in (("low",0),("high",1)):
            with self.subTest(index=index):
                seed=492
                focal=2 # Merely watch the earlier setup events before first choice.
                params=dict(architecture=ARCH,members=[champion,pilot],
                            router=dict(feature="city_supply",direction=direction,split=0))
                a=policy(seed*4+focal,focal,params)
                b=policy(seed*4+focal,focal,params["members"][index])
                def run(bot):
                    seats=[Bot(seed*4+p) for p in range(4)]
                    seats[focal]=bot
                    return simulate(seed,bots=seats,resource_observers=True)
                g,x=run(a)
                h,y=run(b)
                self.assertEqual(a.selected,index)
                self.assertIsNotNone(g.winner)
                self.assertEqual(g.winner,h.winner)
                self.assertEqual(x,y)

    def test_public_geometry_is_board_only(self):
        a=Board.generate(Random(441))
        self.assertEqual(geometry(a),geometry(Board(a.resources,a.numbers,tuple(reversed(a.ports)))))
        self.assertTrue(all(i>0 for i in geometry(a)))

    def test_fit_ranks_only_qualified_rules(self):
        self.assertIsNone(select([dict(rule=1,qualified=False,gain_vs_frozen_members=[.9,.8])]))
        self.assertEqual(select([dict(rule="stable",qualified=True,gain_vs_frozen_members=[.1,.2]),
            dict(rule="skewed",qualified=True,gain_vs_frozen_members=[.05,.4])]),"stable")
