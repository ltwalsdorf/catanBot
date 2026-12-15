from types import SimpleNamespace
import unittest
from unittest.mock import patch
from planning_robber_replacement import configure,damage,menu,restore_odds
from simulator import Action,COSTS


class RobberReplacementTests(unittest.TestCase):
    def test_supplier_stock_is_not_a_mutually_acceptable_trade(self):
        victim=(1,0,0,2,2)
        # The victim would swap excess timber for ore to complete a city. The
        # supplier's only ore is committed to their own development purchase.
        suppliers=((((0,0,1,1,1),1.),),((COSTS["buy"],1.),))
        goals=((COSTS["city"],1.),)
        self.assertAlmostEqual(restore_odds(victim,4,goals,(suppliers,),"stock"),.8)
        self.assertEqual(restore_odds(victim,4,goals,(suppliers,),"matched"),0.)
        surplus=((((0,0,1,1,2),1.),),((COSTS["buy"],1.),))
        self.assertAlmostEqual(restore_odds(victim,4,goals,(surplus,),"matched"),.8)

    def test_bank_stock_can_reduce_impact_without_a_partner(self):
        b=SimpleNamespace(ports=())
        v=SimpleNamespace(board=b,buildings=(),seat=0,scores=(4,7,6,6),bank=(7,7,7,7,7))
        b={1:(((0,0,4,2,3),1.),),2:(),3:()}
        goals=((),((COSTS["city"],1.),),(),())
        open_=damage(v,1,b,goals,"matched")
        v.bank=(7,7,7,7,0)
        self.assertGreater(damage(v,1,b,goals,"matched"),open_)

    def test_no_robbery_override_during_proof_or_empty_victim(self):
        bot=SimpleNamespace(last_certificate=(),last_winning_quote=())
        v=SimpleNamespace(phase="robber")
        self.assertFalse(menu(bot,v,Action("robber",(0,1)),True,"matched"))
        self.assertFalse(menu(bot,v,Action("robber",(0,None)),False,"matched"))

    def test_frozen_pilot_passes_correct_phase_lock_and_control_names(self):
        import train_robber_replacement as tr
        a=Action("robber",(0,1))
        view=SimpleNamespace(seat=2)
        bot=SimpleNamespace(choose=lambda v:a,cert_queue=())
        g=SimpleNamespace(winner=None)
        def advance(move):
            self.assertEqual(move,a)
            g.winner=2
        sim=SimpleNamespace(game=g,decision=lambda:(bot,view),advance=advance)
        with patch.object(tr,"Simulation",return_value=sim), patch.object(tr.core,"seats_for",return_value=()), \
             patch.object(tr,"menu",return_value=()) as matcher:
            result=tr.pilot({},(20847000,0,2))
            self.assertEqual(result[:3],[20847000,0,2])
            self.assertEqual([x.kwargs for x in matcher.call_args_list],
                [{"queued":False,"mode":"matched"},{"queued":False,"mode":"stock"}])

    def test_weight_validation(self):
        self.assertEqual(configure({"mode":"matched","weight":7.5}),("matched",7.5))
        for w in (True,-1,17,float("nan")):
            with self.assertRaises(ValueError):
                configure({"mode":"stock","weight":w})

if __name__=="__main__":unittest.main()
