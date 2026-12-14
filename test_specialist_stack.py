from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace as NS
from pathlib import Path
import json
from planning_specialist_stack import StackBot,policy,read
from planning_winning_offer import WinningOfferBot
from planning_robber_duration import DurationBot
from planning_pace_response import PaceBot
from planning_trade_memory import TradeMemoryBot
from train_specialist_stack import SOURCE,model,measure
from simulator import Action

def sample(mask):
    c=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_bytes())
    modules={}
    for name,(file,key,_) in SOURCE.items():
        modules[name]=json.loads((Path("experiments")/file).read_bytes())["diagnostic_candidate"][key]
    return policy(3,0,model(c,modules,mask))

class SpecialistStackTests(TestCase):
    def test_order_and_selective_scope(self):
        self.assertEqual(StackBot.mro()[:5],[StackBot,TradeMemoryBot,PaceBot,DurationBot,WinningOfferBot])
        t=sample("010")
        self.assertEqual(t.memory[-1],0.)
        self.assertEqual(t.duration[-1],0.)
        self.assertGreater(t.pace[1],0.)
        self.assertEqual(t.modules,(False,True,False))

    def test_certificate_action_and_markers(self):
        t=sample("111")
        a=Action("city",(3,)); t.cert_queue=(a,);t.cert_turn=10
        with patch.object(WinningOfferBot,"choose",return_value=a):
            self.assertEqual(t.choose(NS(turn=10,actions=(a,))),a)
        self.assertIsNone(t.memory_info)
        self.assertIsNone(t.duration_info)
        self.assertIsNone(t.pace_info)

    def test_activation_type(self):
        d={"enabled":[1,True,True],"memory":{},"pace":{},"duration":{}}
        with self.assertRaises(ValueError):read(d)

    def test_paired_fit_weight(self):
        a=[[5,2,4,0,0]]; b=[[5,1,4,0,0]]
        x={"mixed":{"c":a,"s":b},"strict":{"c":b,"s":b},"mirror":{"c":b,"s":b}}
        self.assertAlmostEqual(measure(x,"c","s"),.65*.25)
