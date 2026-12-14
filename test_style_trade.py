from unittest import TestCase
from types import SimpleNamespace as NS
from planning_style_trade import PublicStyle,TOKENS,WIDTH,read,distribution,vector
from planning_trade_memory import COARSE
from simulator import Offer,bundle

def e(k,*data,viewers=None):return NS(kind=k,data=data,viewers=viewers)

class StyleTradeTests(TestCase):
    def test_only_public_actions_for_correct_actor(self):
        b=PublicStyle()
        o=Offer(2,1,bundle([0]),bundle([1]))
        b.observe([e("offer",o),e("reject",1),e("buy",2),e("buy",0,viewers=(0,)),
                   e("build",1,"city"),e("stolen_resource",0,1,0,viewers=(0,1))])
        self.assertEqual(sum(b.vector(0)),0)
        self.assertEqual(b.rows[1],{"reject":1,"city":1})
        self.assertEqual(b.rows[2],{"offer":1,"buy":1})
    
    def test_favor_recent_public_signal_and_cold_start(self):
        m=[[0.]*len(TOKENS) for _ in range(3)]
        m[1][TOKENS.index("buy")]=2.
        a=[0]*len(TOKENS)
        self.assertEqual(distribution(a,m),(1/3,)*3)
        a[TOKENS.index("buy")]=8
        p=distribution(a,m)
        self.assertGreater(p[1],p[0]);self.assertAlmostEqual(sum(p),1.)

    def test_coarse_and_style_share_market_features(self):
        x=(1.,0.,0.,.5,.4)+(0.,)*(COARSE-5)
        m=[[0.]*len(TOKENS) for _ in range(3)]
        y=vector(x,[0]*len(TOKENS),m)
        self.assertEqual(y[:COARSE],x)
        self.assertEqual(y[COARSE:],(0.,)*6)
        self.assertEqual(len(y),WIDTH)

    def test_bad_style_weights(self):
        with self.assertRaises(ValueError):read(dict(style=[],weights=[0.]*WIDTH,generic=[0.]*WIDTH,scale=1.))
