"""Independently compare projected public states against real engine steps."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from simulator import Action, Game
from planning_certified_finish import advance, initial
from planning_route_delta import category, forecast, next_view, main_actions, funded
from board import INCIDENT

class RouteDeltaTest(unittest.TestCase):
    def game(self):
        g=Game(11273310)
        g.phase="main"
        g.turn=20
        g.buildings[0]=(0,1)
        g.roads[INCIDENT[0][0]]=0
        g.players[0].cards=[5,3,3,4,4]
        g.bank=[19-n for n in g.players[0].cards]
        g.players[0].development=[("plenty",15),("knight",16),("roads",17),("monopoly",18)]
        return g

    def test_matches_visible_public_states_and_move_order(self):
        for kind in ("bank","road","city"):
            g=self.game()
            v=g.view()
            a=next(x for x in v.actions if x.kind==kind)
            state=initial(v)
            after=advance(state,0,v.board,a)
            obs,w,placements=next_view(v,state,a,after)
            opts=main_actions(w,after,placements,("knight","monopoly","plenty","roads"))
            g.step(a)
            real=g.view()
            self.assertEqual(opts,real.actions)
            self.assertEqual((w.hand,w.hand_sizes,w.bank,w.buildings,w.roads,w.scores,w.road_award),
                             (real.hand,real.hand_sizes,real.bank,real.buildings,real.roads,real.scores,real.road_award))
            self.assertEqual(obs,next(g.resource_views(0,(0,))))
            self.assertEqual(funded(w,after),{x.kind for x in real.actions}&{"road","city","settlement","buy"})

    def test_unknown_is_not_no_point_and_does_not_touch_policy(self):
        bot=SimpleNamespace(dev_played=False,dev_history_seen=True,observed=[])
        bot.observe=lambda v:None
        g=self.game();v=g.view()
        city=next(x for x in v.actions if x.kind=="city")
        self.assertEqual(category(v,(city,),forecast(bot,v,Action("buy"))),"unknown")
        self.assertEqual(category(v,(city,),forecast(bot,v,Action("end"))),"none")
        with patch("planning_route_delta.WinningOfferBot.choose",return_value=Action("end")):
            ref=forecast(bot,v,city)
        self.assertEqual(ref.path,(city,))
        self.assertEqual(category(v,(city,),ref),"same")
        self.assertEqual(category(v,(Action("settlement",(99,)),),ref),"different")

if __name__=="__main__":unittest.main()
