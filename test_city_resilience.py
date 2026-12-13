from types import SimpleNamespace
from unittest import TestCase
from planning_city_resilience import ResilienceBot,metrics,candidates,valid
from planning_winning_offer import WinningOfferBot
from simulator import Action
from unittest.mock import patch

BASE={"strength":3,"weights":[1,.15,0,0,-.52],"max_gap":4,"same_kind":True}

class CityResilienceTests(TestCase):
    def test_reject_invalid_checkpoint_data(self):
        for bad in ({"strength":float("nan")},{"max_gap":True},{"weights":[1,0]},
                    {"same_kind":0},{"weights":[100,0,0,0,0]}):
            with self.assertRaises(ValueError):valid({**BASE,**bad})

    def test_outage_uses_public_concentration(self):
        board=SimpleNamespace(numbers=(6,8,0),resources=(3,4,None))
        concentrated=((2,0,0,0),(0,0,0,0),(0,0,0,0))
        split=((1,0,0,0),(1,0,0,0),(0,0,0,0))
        a=metrics(board,concentrated,2,0,(5,5,5,5))
        b=metrics(board,split,2,0,(5,5,5,5))
        self.assertEqual(a[-1],b[-1])
        self.assertGreater(b[0],a[0])
        self.assertGreater(b[2],a[2])
        self.assertGreater(b[3],a[3])

    def test_public_shared_tile_suppresses_unique_target_penalty(self):
        board=SimpleNamespace(numbers=(6,3,0),resources=(3,4,None))
        own=((2,0,0,0),(1,0,0,0),(0,0,0,0))
        shared=((2,2,0,0),(1,0,0,0),(0,0,0,0))
        a=metrics(board,own,2,0,(5,8,5,5))
        b=metrics(board,shared,2,0,(5,8,5,5))
        self.assertGreater(b[0],a[0])
        self.assertEqual(b[-1],a[-1])

    def test_protects_certificates_and_late_turns(self):
        a,b,c=Action("city",(0,)),Action("city",(1,)),Action("settlement",(2,))
        v=SimpleNamespace(phase="main",offer=None,scores=(7,0,0,0),seat=0,actions=(a,b,c))
        bot=object.__new__(ResilienceBot)
        bot.resilience=valid(BASE)
        bot.cert_queue=(a,)
        bot.last_certificate=()
        bot.last_winning_quote=()
        with patch.object(WinningOfferBot,"choose",return_value=a):
            self.assertEqual(bot.choose(v),a)
        mock=SimpleNamespace(score=lambda v,a: 16-a.args[0])
        self.assertEqual([x[0] for x in candidates(mock,v,a,4,True)],[a,b])
        v.scores=(8,0,0,0)
        self.assertEqual(candidates(mock,v,a,4,False),())
        v.scores=(7,0,0,0);v.offer="pending"
        self.assertEqual(candidates(mock,v,a,4,False),())
