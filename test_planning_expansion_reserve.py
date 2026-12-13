import unittest
from copy import deepcopy
from dataclasses import replace
from simulator import Action,Game,bundle
from planning_expansion_reserve import FEATURES,opportunities,policy,projected,routes
from test_planning_opening_tempo import cfg

class ReserveTests(unittest.TestCase):
    @staticmethod
    def simulated(seed):
        g=Game(seed)
        for _ in range(16):
            g.step(g.legal_actions()[0])
        g.step(Action("roll"))
        while g.phase!="main":
            g.step(g.legal_actions()[0])
        return g

    def test_projection_matches_game_for_every_supported_legal_move(self):
        found=set()
        for seed in range(8915000,8915008):
            game=self.simulated(seed)
            game.transfer(None,game.actor,(5,3,3,5,5))
            view=game.view()
            for a in view.actions:
                if a.kind not in ("settlement","city","road","bank","end"):continue
                b,r,h,bank=projected(view,a)
                g=deepcopy(game)
                g.step(a);g.check_invariants()
                self.assertEqual((b,r,h,bank),(tuple(g.buildings),tuple(g.roads),tuple(g.players[view.seat].cards),tuple(g.bank)))
                found.add(a.kind)
        self.assertTrue({"road","bank","end","city"}<=found)

    def test_hypothetical_routes_match_simulator_legal_followup(self):
        for seed in range(8915000,8915008):
            game=self.simulated(seed)
            seat=game.actor
            game.transfer(None,seat,(5,5,2,2,0))
            v=game.view()
            direct,follow=routes(v.buildings,v.roads,seat)
            self.assertEqual(direct,{a.args[0] for a in v.actions if a.kind=="settlement"})
            reached=set()
            for a in v.actions:
                if a.kind=="road":
                    g=deepcopy(game);g.step(a)
                    reached.update(x.args[0] for x in g.legal_actions() if x.kind=="settlement")
            self.assertEqual(follow,reached-direct)

    def test_protected_proofs_and_other_phases_cannot_be_overridden(self):
        g=self.simulated(8915011);b=policy(91,g.actor,cfg())
        v=g.view()
        for phase in ("roll","free_road","setup_settlement","robber"):
            self.assertFalse(opportunities(b,replace(v,phase=phase),Action("end"),2.85))
        b.last_certificate=(Action("road",(0,)),)
        self.assertFalse(opportunities(b,v,Action("end"),2.85))

    def test_no_rival_hidden_cards_and_no_score_rng(self):
        g=self.simulated(8915012);b=policy(91,g.actor,cfg())
        r,s=[k for k in range(4) if k!=g.actor][:2]
        g.transfer(None,r,bundle([1]));g.transfer(None,s,bundle([2]))
        g.transfer(None,g.actor,(4,3,1,2,1))
        v=g.view();a=b.choose(v)
        state=b.rng.getstate()
        old=opportunities(b,v,a,2.85)
        g.players[r].cards[1]-=1;g.players[r].cards[2]+=1
        g.players[s].cards[2]-=1;g.players[s].cards[1]+=1
        self.assertEqual(v,g.view())
        self.assertEqual(old,opportunities(b,g.view(),a,2.85))
        self.assertEqual(state,b.rng.getstate())
        self.assertTrue(all(t[0] in v.actions and len(t[1])==len(FEATURES) for t in old))
