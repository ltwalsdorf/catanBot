"""Protocol checks: separate seeds, balanced directions, board-cluster differences."""
from collections import Counter
import unittest

from survey_midgame_branches import DIRS, PANELS, direction, effect, choose_alternative
from simulator import Action
from types import SimpleNamespace


class MidgameSurveyTests(unittest.TestCase):
    def test_panels_and_directions_are_balanced(self):
        bands=[set(range(seed,seed+n)) for seed,n,_ in PANELS.values()]
        self.assertEqual(len(set.union(*bands)),sum(map(len,bands)))
        for _,n,strict in PANELS.values():
            c=Counter(direction(i,p,strict) for i in range(n) for p in range(4))
            self.assertEqual(set(c),set(DIRS))
            self.assertEqual(len(set(c.values())),1)

    def test_effects_use_board_clusters_not_tapes_as_independent_games(self):
        k="bank:end"
        def row(seed,old,new):
            x=lambda n:[n,0,30,{"points_built":n}]
            return dict(assigned=k,seed=seed,opportunities={k:2},
                        case={"tapes":[[j,x(old),x(new)] for j in (1,2)]})
        e=effect([row(0,0,1),row(0,0,1),row(1,1,0)],k)
        self.assertEqual((e["boards"],e["cases"],e["tape_net_wins"],e["gain"],e["exposed"]),
                         (2,3,[1,1],0.,6))

    def test_only_exact_legal_sibling_actions_ranked(self):
        v=SimpleNamespace(actions=[Action("end"),Action("bank",(0,1)),Action("bank",(0,3)),Action("offer")])
        b=SimpleNamespace(score=lambda v,a,roads:a.args[1])
        self.assertEqual(choose_alternative(b,v,"bank"),Action("bank",(0,3)))

if __name__=="__main__":unittest.main()
