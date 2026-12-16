import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from planning_partner_condition import PublicPrices,policy,settings,read
from planning_winning_offer import policy as baseline
from simulator import Event,Offer,bundle
from run import Simulation
from train_partner_condition import make

ROOT=Path(__file__).resolve().parents[2]
CONTROL=json.loads((ROOT/"docs/models/planning-robust-evolution-70.json").read_text())

def event(k,*args):return Event(k,args)

class PartnerConditionTests(unittest.TestCase):
    def test_public_reject_censor_and_broadcast_actor(self):
        h=PublicPrices()
        o=Offer(0,1,bundle([0]),bundle([1,1]))
        h.observe(SimpleNamespace(events=(event("offer",o),event("reject",1),event("reject",2),
             event("accept",3),event("cancel",0))))
        self.assertEqual([h.evidence(s,0) for s in range(4)],[(0,0),(1,0),(1,0),(0,0)])

    def test_verified_payers_both_roles(self):
        h=PublicPrices()
        o=Offer(0,1,bundle([0,0]),bundle([1]))
        q=Offer(0,2,bundle([0]),bundle([1,1]))
        h.observe(SimpleNamespace(events=(event("trade",o),event("trade",q))))
        self.assertEqual([h.evidence(s,0) for s in range(4)],[(1,1),(0,0),(1,1),(0,0)])
        h.observe(SimpleNamespace(events=(event("turn",0),)*37))
        self.assertEqual(h.turn,37)
        self.assertEqual(h.evidence(0,37),(0,0))

    def test_recipient_specific_and_sparse_fallback(self):
        q=policy(1,0,make(CONTROL,"selective","quiet"))
        r=policy(1,0,make(CONTROL,"extractive","responsive"))
        o=Offer(0,1,bundle([0]),bundle([1,1]))
        ev=(event("offer",o),event("reject",1),event("offer",o),event("trade",o),
            event("offer",o),event("reject",2),event("offer",o),event("reject",2))
        for b in (q,r):b.prices.observe(SimpleNamespace(events=ev))
        v=SimpleNamespace(turn=1)
        self.assertEqual([q.active(v,s) for s in (1,2,3)],[False,True,False])
        self.assertEqual([r.active(v,s) for s in (1,2,3)],[True,False,False])

    def test_no_adaptation_exact_on_full_game(self):
        seed=14668011
        def bots(factory):
            return [factory(seed*4+s,s,CONTROL) for s in range(4)]
        a=Simulation(seed,bots(baseline),resource_observers=True)
        adapted=bots(baseline)
        q=policy(seed*4,0,make(CONTROL,"selective","quiet"))
        q.active=lambda v,s:False
        adapted[0]=q
        b=Simulation(seed,adapted,resource_observers=True)
        for _ in range(20000):
            m,w=a.decision();n,v=b.decision()
            x=m.choose(w);y=n.choose(v)
            self.assertEqual(x,y)
            a.advance(x);b.advance(y)
            self.assertEqual(a.game.winner,b.game.winner)
            if a.game.winner is not None:break
        else:self.fail("Bench game did not finish")

    def test_always_arm_matches_same_global_weights(self):
        seed=14668022
        c=make(CONTROL,"extractive","always")
        q=policy(seed*4,0,c)
        plain=json.loads(json.dumps(CONTROL))
        for k,v in zip(("counteroffer","trade_premium","trade_defense"),q.special):plain[k]=vars(v)
        def sim(b):
            return Simulation(seed,[b]+[baseline(seed*4+s,s,CONTROL) for s in range(1,4)],resource_observers=True)
        a=sim(q);b=sim(baseline(seed*4,0,plain))
        for _ in range(20000):
            m,w=a.decision();n,v=b.decision()
            x=m.choose(w);y=n.choose(v)
            self.assertEqual(x,y)
            a.advance(x);b.advance(y)
            if a.game.winner is not None:break
        else:self.fail("Bench game did not finish")

    def test_invalid_config_not_coerced(self):
        for bad in (None,0,{"mode":"quiet","tune":"selective","evidence":True},
                    {"mode":"cautious","tune":"selective","evidence":2}):
            with self.assertRaises(ValueError):read(bad)

if __name__=="__main__":unittest.main()
