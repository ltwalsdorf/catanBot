import unittest
from types import SimpleNamespace
from unittest.mock import patch

from simulator import Action
from train_exact_advisor_rank import options


class ExactAdvisorTests(unittest.TestCase):
    def test_bank_reference_has_same_rate(self):
        anchor=Action("buy")
        quote=Action("bank",(0,1))
        own=Action("bank",(0,2))
        cheaper=Action("bank",(1,2))
        sc={quote:1,own:2,cheaper:10}
        bot=SimpleNamespace(score=lambda v,a:sc[a])
        view=SimpleNamespace(actions=[quote,own,cheaper,anchor],buildings=(),seat=0,
                             board=SimpleNamespace(ports=()))
        with patch("train_exact_advisor_rank.bank_rate",side_effect=lambda p,b,s,r:4-r):
            self.assertEqual(options(bot,view,anchor,quote),own)
            self.assertIsNone(options(bot,view,anchor,own))
            self.assertIsNone(options(bot,view,anchor,Action("bank",(2,0))))
