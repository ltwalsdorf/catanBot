import unittest,json
from copy import deepcopy
from planning_graph_residual import HEADS,INPUTS,WIDTH,embed,public_graph,value,pool,policy
from planning_winning_offer import WinningOfferBot
from simulator import Action,Game,bundle
from test_planning_trade_defense import RELEASE

def data():
    w0=[[0.]*INPUTS for _ in range(WIDTH)];w0[0][0]=1.4
    own=[[0.]*WIDTH for _ in range(WIDTH)];own[0][0]=.6
    msg=[[0.]*WIDTH for _ in range(WIDTH)];msg[0][0]=1.1
    head=[[0.]*WIDTH for _ in range(HEADS)]
    for h in head:h[0]=1.
    return {"w0":w0,"b0":[0.]*WIDTH,"self":own,"msg":msg,"b1":[0.]*WIDTH,"head":head,"base":[.18]*HEADS}

def config(w):
    return RELEASE|{"architecture":"planning-graph-residual-v1",
        "commit_finish":{"trade":True,"knight":True,"deep":True,"budget":670},
        "winning_offer":{"max_pay":3,"min_close":.12},
        "graph_residual":{"network":w,"messages":True,"floor":.01,"early":True,"kinds":"both"}}

class GraphResidualTests(unittest.TestCase):
    def test_public_graph_hides_allocation_and_matches_actual_connectivity(self):
        from board import NEIGHBORS
        g=Game(8855001);g.transfer(None,2,bundle([1]));g.transfer(None,3,bundle([2]))
        h=deepcopy(g);h.players[2].cards,h.players[3].cards=h.players[3].cards,h.players[2].cards
        x,a=public_graph(g.view())
        self.assertEqual(public_graph(h.view()),(x,a))
        self.assertEqual(len(x),54)
        self.assertTrue(all(len(row)==INPUTS for row in x))
        self.assertTrue(all(len(row)==len(n) and abs(sum(row)-1)<1e-7 for row,n in zip(a,NEIGHBORS)))

    def test_scalar_browser_runtime_matches_training_numpy(self):
        import numpy as np
        from fit_graph_residual import arrays,forward
        g=Game(8855002);x,a=public_graph(g.view());w=data()
        ia,ib=g.legal_actions()[:2]
        row=[0,x,a,(ia.args[0],)*2,(ib.args[0],)*2,0,.1,[0,3],[1,0]]
        p=[np.asarray(w[k],dtype=np.float32) for k in ("w0","b0","self","msg","b1","head","base")]
        for i in (0,2,3):p[i]=p[i].T
        for mode in (True,False):
            score,_=forward(p,*arrays([row])[:-1],mode)
            h=embed(x,a,w,mode)
            self.assertAlmostEqual(float(score[0]),value(h,w,0,ia,ib,.1),places=5)
        self.assertNotEqual(embed(x,a,w,True),embed(x,a,w,False))

    def test_produces_legal_actions_on_both_placements_and_stays_small(self):
        cfg=config(data());self.assertLess(len(json.dumps(cfg).encode()),8192)
        g=Game(8855003)
        for _ in range(16):
            b=policy(31+g.actor,g.actor,cfg)
            v=g.view();a=b.choose(v)
            self.assertIn(a,v.actions)
            g.validate(a);g.step(a);g.check_invariants()
        self.assertEqual(g.phase,"roll")

    def test_pinned_champion_object_is_unchanged(self):
        g=Game(8855003)
        cfg=config(data());cfg["architecture"]="planning-winning-offer-v1";cfg.pop("graph_residual")
        b=policy(31,0,cfg)
        self.assertIs(type(b),WinningOfferBot)

if __name__=="__main__":unittest.main()
