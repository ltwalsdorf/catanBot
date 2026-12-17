import unittest
from types import SimpleNamespace
from unittest.mock import patch
import training
from simulator import Action,Offer
import train_trade_denial_rank as t

class TradeDenialTest(unittest.TestCase):
    def setUp(self):
        self.v=SimpleNamespace(phase="main",offer=Offer(2,0,(1,0,0,0,0),(0,0,0,0,1)),seat=0,
            scores=(4,5,6,4), actions=(Action("accept"),Action("reject"),Action("counter")),turn=22,
            hand=(4,0,0,2,2),hand_sizes=(8,4,3,4),board=SimpleNamespace(ports=()),
            buildings=((0,1),(2,1),(2,2)),bank=(8,8,8,8,8),robber=0)
    def test_fallback_needs_payable_exact_city_exchange(self):
        self.assertEqual(t.city_bank_fallback(self.v),1)
        self.v.bank=(8,8,8,8,0)
        self.assertEqual(t.city_bank_fallback(self.v),0)
        self.v.bank=(8,8,8,8,8)
        self.v.hand=(3,0,0,2,2)
        self.assertEqual(t.city_bank_fallback(self.v),0)
    def test_city_ore_gain_and_literal_accept(self):
        with patch("train_trade_denial_rank.production",return_value=[(.15,)*5]*4):
            p=t.realize(None,self.v,Action("accept"),{},19)["accept>reject"]
        x=dict(zip(t.FEATURES,p["x"],strict=True))
        self.assertEqual(x["maker_city_material_gain"],1)
        self.assertEqual(x["own_city_bank_fallback"],1)
        self.assertEqual(p["actions"],[["accept",[]],["reject",[]]])
    def test_counter_does_not_require_accept_to_be_legal(self):
        self.v.actions=(Action("counter"),Action("reject"))
        counter=Action("counter",(2,(0,0,0,1,0),(1,0,0,0,0)))
        with patch("train_trade_denial_rank.production",return_value=[(.15,)*5]*4):
            p=t.realize(None,self.v,counter,{},19)["counter>reject"]
            self.assertFalse(t.realize(None,self.v,Action("accept"),{},19))
        self.assertEqual(p["actions"][0],["counter",[2,[0,0,0,1,0],[1,0,0,0,0]]])
    def test_coverage_must_clear_both_predeclared_directions(self):
        with patch.object(t.core,"schedule",return_value=({"directions":["accept>reject"]},{"fit":[1]})):
            report,sel=t.gate({})
        self.assertEqual(report["preassigned"],["accept>reject","counter>reject"])
        self.assertEqual(sel,{})
    def test_gate_projects_economics_without_mutating_replay_data(self):
        x=list(range(len(t.FEATURES)))
        p={"x":x,"step":7}
        r=dict(seed=10,seat=1,order=0,strict=False,menus={t.DIRECTIONS[0]:p})
        def schedule(data):
            projected=data["fit"][0]["menus"][t.DIRECTIONS[0]]
            self.assertEqual(projected["x"][t.core.EXPLICIT],
                [t.FEATURES.index(k) for k in t.GATE_FEATURES])
            return {"directions":list(t.DIRECTIONS)},{"fit":[{**r,"direction":t.DIRECTIONS[0],
                "position":projected}]}
        with patch.object(t.core,"schedule",side_effect=schedule):
            _,selected=t.gate({"fit":[r]})
        self.assertEqual(selected["fit"][0]["position"],p)
        self.assertEqual(p["x"],list(range(len(t.FEATURES))))
