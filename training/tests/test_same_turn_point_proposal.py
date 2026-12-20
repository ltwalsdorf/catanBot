from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from simulator import Action
import train_same_turn_point_proposal as lab


class SameTurnProposalTest(TestCase):
    def test_requires_same_turn_access_missing_from_score_proposal(self):
        anchor=Action("road",(0,))
        top=Action("end")
        route=Action("bank",(0,1))
        point=Action("city",(3,))
        v=SimpleNamespace(phase="main",offer=None,scores=(4,3,3,3),seat=0,
                          turn=20,actions=[anchor,top,route],hand=(1,2,3,4,5))
        bot=SimpleNamespace(score=lambda v,m:{anchor:10,top:9,route:8}[m])
        root=object()
        state={anchor:object(),route:object()}
        with patch.object(lab.core,"initial",return_value=root), \
             patch.object(lab.core,"pay",side_effect=lambda v,r,m:state[m]), \
             patch.object(lab.core,"signature",return_value=(4,2)), \
             patch.object(lab.core,"score",return_value=4), \
             patch.object(lab,"available_points",side_effect=lambda v,n:(point,) if n is state[route] else ()):
            out=lab.menu(bot,v,anchor,3,{})
            self.assertEqual(out["city:opens"]["actions"],[["road",[0]],["end",[]],["bank",[0,1]]])
            self.assertEqual(out["city:opens"]["target"],["city",[3]])
            self.assertEqual(lab.menu(bot,v,anchor,3,out),{})

    def test_refuses_near_win(self):
        self.assertEqual(lab.menu(None,SimpleNamespace(phase="main",offer=None,scores=(9,4,4,4)),
                                  Action("end"),3,{}),{})
