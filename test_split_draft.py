from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from planning_snake import Snake
from planning_split_draft import SplitDraftBot, read, specialize
from planning_winning_offer import WinningOfferBot
from simulator import Action
from train_split_draft import GRID, fit, key

class SplitDraftTests(TestCase):
    def test_zero_exact_and_nonzero_direction(self):
        p=Snake(1,.5,.5,1,.25,.1)
        self.assertEqual(p,specialize(p,0))
        self.assertGreater(specialize(p,1).city,p.city)
        self.assertGreater(specialize(p,-1).synergy,p.synergy)
        self.assertEqual(specialize(p,1).port,p.port)

    def test_phase_pick_and_restore(self):
        bot=SplitDraftBot.__new__(SplitDraftBot)
        bot.lookahead=Snake(city=1)
        old=bot.lookahead
        bot.strengths=(-1,1)
        bot.draft=tuple(specialize(old,k) for k in bot.strengths)
        a=Action("settlement",(12,)); seen=[]
        def spy(v):
            seen.append(bot.lookahead)
            return a
        with patch.object(WinningOfferBot,"choose",side_effect=spy):
            for phase, build in (("setup_settlement",None),("setup_settlement",(0,1)),("main",(0,1))):
                self.assertEqual(bot.choose(SimpleNamespace(phase=phase,seat=0,buildings=(build,))),a)
                self.assertIs(bot.lookahead,old)
        self.assertEqual(seen,[*bot.draft,old])

    def test_reject_malformed(self):
        for x in ([1], [1,2], [True,0], [1.,0], (1,0)):
            with self.assertRaises(ValueError):read(x)

    def test_pooled_control_fitted_on_same_rows(self):
        rows={key(*p):[[71,2 if p==(-1,1) else int(p==(1,1)),4,0,16]] for p in GRID}
        a,b,_=fit(rows,rows)
        self.assertEqual((a,b),((-1,1),(1,1)))
