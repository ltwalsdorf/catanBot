import unittest
from copy import deepcopy
from unittest.mock import patch
from planning_learned_quote import FEATURES,menu,search_model,policy
from planning_commit_finish import CommitFinishBot
from simulator import Action
from test_planning_commit_finish import trade_position,play_checked
from test_planning_trade_defense import RELEASE


def bot():
    weights=[0.]*len(FEATURES)
    weights[FEATURES.index("afford")]=2.
    return policy(77,0,RELEASE|{"architecture":"planning-learned-quote-v1",
        "commit_finish":{"trade":True,"knight":True,"deep":True,"budget":670},
        "winning_offer":{"max_pay":3,"min_close":.12},
        "learned_quote":{"weights":weights,"blend":1.,"floor":.10}})

class LearnedQuoteTests(unittest.TestCase):
    def position(self):
        g=trade_position();g.step(Action("cancel"));b=bot()
        # A deterministic test posterior supplied by the caller, not read by the model.
        trust={1:{(0,0,1,0,1):1.}}
        b.beliefs=lambda p:trust.get(p,{})
        return g,b

    def test_models_both_prices_and_preserves_public_menu(self):
        g,b=self.position();g.transfer(None,2,(0,1,0,0,0));v=g.view()
        proposals=menu(b,v)
        self.assertTrue(any(sum(a.args[1]) in (2,3) for a,*_ in proposals))
        self.assertTrue(any(sum(a.args[2])==2 for a,*_ in proposals))
        for a,_,_,x,_ in proposals:
            g.validate(a)
            self.assertEqual(len(x),len(FEATURES))
        other=deepcopy(g)
        other.players[1].cards=[0,1,0,0,1]
        other.players[2].cards=[0,0,1,0,0]
        # Hold the public observation and supplied beliefs fixed; no true hands read.
        self.assertEqual(v,other.view())
        self.assertEqual(proposals,menu(b,other.view()))

    def test_direct_acceptance_still_requires_engine_confirmation(self):
        g,b=self.position();v=g.view()
        with patch.object(CommitFinishBot,"choose",return_value=Action("end")):
            proposed=b.choose(v)
        self.assertEqual(proposed.kind,"offer")
        self.assertFalse(b.cert_queue)
        g.step(proposed);g.step(Action("accept"))
        a=b.choose(g.view())
        self.assertEqual(a.kind,"confirm")
        line=b.last_certificate
        play_checked(self,g,line)

    def test_rejection_never_transfers_and_no_reoffer(self):
        g,b=self.position()
        with patch.object(CommitFinishBot,"choose",return_value=Action("end")):
            a=b.choose(g.view());h=g.view().hand
            g.step(a);g.step(Action("reject"))
            self.assertEqual(g.view().hand,h)
            self.assertEqual(b.choose(g.view()),Action("end"))
            self.assertFalse(b.cert_queue)

if __name__=="__main__":unittest.main()
