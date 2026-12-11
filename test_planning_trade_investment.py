import unittest
from planning_trade_investment import FEATURES,policy,qualifying,read_invest
from simulator import Action,Game,bundle
from test_planning_trade_defense import RELEASE


def candidate(floor=.05,turn=80):
    d={**RELEASE,"architecture":"planning-trade-investment-v1",
       "trade_defense":{"loss":14.,"own_build":0.,"opponent":0.,"immediate_threat":0.,"reserve":0.},
       "trade_investment":{"weights":[.30]+[0.]*(len(FEATURES)-1),"floor":floor,"max_turn":turn}}
    b=policy(1,0,d)
    b.tracker=None
    return b


def quote():
    g=Game(119)
    g.phase="main"
    g.buildings[0]=(0,1)
    g.transfer(None,0,bundle([0,0,3,3,4,4]))
    g.transfer(None,1,bundle([2,4]))
    g.step(Action("offer",(1,bundle([0]),bundle([2]))))
    g.step(Action("counter",(0,bundle([4]),bundle([0,0]))))
    return g


class InvestmentTest(unittest.TestCase):
    def test_actual_active_target_can_invest_in_a_nonwinning_city(self):
        g=quote()
        b=candidate()
        a,x=qualifying(b,g.view())
        self.assertEqual(a,Action("accept"))
        self.assertEqual(dict(zip(FEATURES,x))["city"],1)
        self.assertEqual(b.choose(g.view()),Action("accept"))
        g.step(b.choose(g.view()))
        self.assertEqual(g.actor,0)
        self.assertEqual(b.choose(g.view()),Action("confirm"))
        g.step(Action("confirm"))
        g.step(next(a for a in g.legal_actions() if a.kind=="city"))
        self.assertEqual(g.score(0),2)
        self.assertIsNone(b.invest_approved)

    def test_model_keeps_defense_when_signal_below_floor(self):
        g=quote()
        b=candidate(floor=.50)
        # In this fixture the released parent rejects or counters.
        self.assertIn(b.choose(g.view()).kind,("reject","counter"))

    def test_off_turn_city_is_not_an_investment(self):
        g=quote()
        g.active=g.turn=1
        self.assertIsNone(qualifying(candidate(),g.view()))

    def test_loading_guards_training_metadata(self):
        with self.assertRaises(ValueError):
            read_invest({"weights":[0.]*len(FEATURES),"floor":0,"max_turn":-1})

if __name__=="__main__":unittest.main()
