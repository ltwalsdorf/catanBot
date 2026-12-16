from pathlib import Path
import json
import unittest
from unittest.mock import patch
from planning_commit_finish import CommitFinishBot
from planning_winning_retry import Refusal,read,policy
from simulator import Action,Event,bundle
from test_planning_commit_finish import trade_position
from train_winning_retry import build

C=json.loads((Path(__file__).resolve().parents[2]/"docs/models/planning-robust-evolution-70.json").read_text())

class WinningRetryTests(unittest.TestCase):
    def pair(self):
        g=trade_position()
        g.step(Action("cancel"))
        g.transfer(None,2,bundle([4,2]))
        b=policy(44,0,build(C,"balanced"))
        b.tracker=None
        # Known hands simplify only the fixture; live policy uses finite public
        # resource beliefs, as the independent game audit verifies.
        b.beliefs=lambda s:{tuple(g.players[s].cards):1.}
        def step(a):
            off=len(g.events)
            g.step(a);g.check_invariants()
            b.observe(next(g.resource_views(off,[0])))
        return g,b,step

    def test_direct_refusal_opens_one_different_recipient_retry(self):
        g,b,step=self.pair()
        h=g.view().hand
        with patch.object(CommitFinishBot,"choose",return_value=Action("end")):
            first=b.choose(g.view())
            self.assertEqual(first.kind,"offer")
            step(first);step(Action("reject"))
            self.assertEqual(g.view().hand,h)
            second=b.choose(g.view())
            self.assertEqual(second.kind,"offer")
            self.assertNotEqual(first.args[0],second.args[0])
            self.assertTrue(b.last_winning_retry and b.refusal.used)
            self.assertFalse(b.cert_queue)
            step(second);step(Action("reject"))
            self.assertEqual(b.choose(g.view()),Action("end"))
            self.assertEqual(g.view().hand,h)
            self.assertFalse(b.cert_queue)

    def test_second_quote_terminal_suffix_is_recomputed_after_acceptance(self):
        g,b,step=self.pair()
        with patch.object(CommitFinishBot,"choose",return_value=Action("end")):
            step(b.choose(g.view()));step(Action("reject"))
            a=b.choose(g.view());self.assertEqual(a.kind,"offer")
            quote=b.last_winning_retry
            self.assertTrue(quote[1])
            step(a)
            self.assertFalse(b.cert_queue)
            step(Action("accept"))
            self.assertFalse(b.cert_queue)
        self.assertEqual(b.choose(g.view()),Action("confirm"))
        step(Action("confirm"))
        for _ in range(6):
            if g.winner is not None:break
            step(b.choose(g.view()))
        self.assertEqual(g.winner,0)

    def test_unrelated_ordinary_counters_and_cancels_are_never_refusals(self):
        a=Action("offer",(1,bundle([0]),bundle([4])))
        for stop in ("counter","cancel","trade","accept","win","turn"):
            r=Refusal()
            r.nominate(a,4)
            r.observe((Event(stop,(1,)),Event("reject",(1,))))
            self.assertIsNone(r.refused)
        r=Refusal()
        r.observe((Event("reject",(1,)),))
        self.assertIsNone(r.refused)

    def test_config_limit_is_strictly_bounded(self):
        v=build(C,"balanced")["winning_retry"]
        for key,bad in (("limit",True),("close",float("nan")),("pay",4),("points",7)):
            with self.assertRaises(ValueError):read({**v,key:bad})
