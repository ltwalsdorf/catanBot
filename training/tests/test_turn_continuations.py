import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from planning_turn_continuations import ARCH, configure, observed, policy, choices
from planning_winning_offer import policy as baseline
from run import Simulation
from simulator import Action, Event

C = json.loads((Path(__file__).resolve().parents[2] / "docs/models/planning-robust-evolution-70.json").read_text())


class ContinuationTests(TestCase):
    def test_uses_completed_public_action_not_offer_or_repeated_setup(self):
        def see(old, *events):
            return observed(old, SimpleNamespace(seat=1, events=events))
        offer = SimpleNamespace(maker=1, target=3)
        self.assertEqual(see("city", Event("offer", (offer,)), Event("accept", (3,))), "city")
        self.assertEqual(see("city", Event("trade", (offer,))), "trade")
        self.assertEqual(see("city", Event("turn", (2,)), Event("bank_trade",(2,))), "")
        self.assertEqual(see("", Event("build", (1,"settlement", 4, (0,)*5))), "")
        self.assertEqual(see("trade", Event("build", (1,"road", 4, (1,1,0,0,0)))), "road")

    def test_invalid_table_and_no_matching_history(self):
        for table in (None, {"table":{"fake:city:end:buy":.1}},
                      {"table":{"engine:buy:end:buy":True}}, {"table":{"engine:city:buy:buy":.1}}):
            with self.assertRaises(ValueError):
                configure(table)
        a, b = Action("end"), Action("buy")
        table = configure({"table":{"engine:city:end:buy":.2}})
        self.assertEqual(choices(table, "engine","city",a,[(b,0.)]),b)
        self.assertEqual(choices(table, "engine","bank",a,[(b,0.)]),a)

    def test_empty_config_is_exact_over_an_entire_game(self):
        seed = 15367677
        cfg = {**C, "architecture":ARCH, "continuations":{"table":{}}}
        a,b = (Simulation(seed, [p(seed*4+s,s,c) for s in range(4)], resource_observers=True)
               for p,c in ((policy,cfg),(baseline,C)))
        for _ in range(20000):
            x,v = a.decision()
            y,w = b.decision()
            step = x.choose(v)
            self.assertEqual(step,y.choose(w))
            a.advance(step)
            b.advance(step)
            if a.game.winner is not None:
                self.assertEqual(a.game.winner,b.game.winner)
                return
        self.fail("Unfinished identity game")
