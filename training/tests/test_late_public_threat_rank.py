import unittest
from types import SimpleNamespace
from unittest.mock import patch

import training
import train_late_public_threat_rank as t


class LatePublicThreatRankTest(unittest.TestCase):
    def test_certified_wins_take_priority_even_at_nine(self):
        a,b=t.Action("buy"),t.Action("bank",(0,1))
        v=SimpleNamespace(phase="main",offer=None,seat=0,scores=(8,9,7,6),actions=[a,b])
        bot=SimpleNamespace(score=lambda *_:0.)
        with patch.object(t.c,"initial",return_value=None), \
             patch.object(t.c,"signature",return_value=(8,0.,0.,0.)), \
             patch.object(t,"certificate",return_value=(t.Action("city",(1,)),)):
            self.assertIsNone(t.menu(bot,v,a,20))

    def test_an_immediately_winning_paid_alternative_vetoes_menu(self):
        a,b=t.Action("buy"),t.Action("city",(0,))
        v=SimpleNamespace(phase="main",offer=None,seat=0,scores=(9,9,7,6),actions=[a,b])
        bot=SimpleNamespace(score=lambda *_:0.)
        with patch.object(t.c,"initial",return_value=None), \
             patch.object(t.c,"signature",side_effect=[(9,0.),(10,0.)]):
            self.assertIsNone(t.menu(bot,v,a,20))

    def test_sampling_requires_both_threat_bands(self):
        def rows(start):
            return [dict(seed=start+i,seat=i%4,order=i%6,strict=s,
                         menus=[dict(key=k,direction=d) for k in ("rival9","rival7-8")
                                for d in ("road>city","bank>buy")])
                    for s in (False,True) for i in range(40)]
        _,p=t.schedule(dict(fit=rows(100),hold=rows(200)))
        self.assertEqual([len(p[k]) for k in ("fit","hold")],[64,48])
        self.assertEqual(t.schedule(dict(fit=rows(100),hold=rows(200)[:10]))[1],{})
