import json,unittest
from copy import deepcopy
from planning_opening_tempo import FEATURES,opening,options,policy
from simulator import Game,bundle
from test_planning_trade_defense import RELEASE

def cfg(active=False):
    ans=RELEASE|{"architecture":"planning-winning-offer-v1",
        "commit_finish":{"trade":True,"knight":True,"deep":True,"budget":670},
        "winning_offer":{"max_pay":3,"min_close":.12}}
    if active:
        w=[0.]*len(FEATURES);w[3]=.28;w[5]=-.3;w[6]=-.2
        ans.update(architecture="planning-opening-tempo-v1",
            opening_tempo={"early_weights":w,"win_weights":w,"mix":.5,"floor":.0,"close":.55,"stage":"both"})
    return ans

class OpeningTempoTests(unittest.TestCase):
    def test_reconstructs_legacy_total_and_never_advances_policy_rng(self):
        for seed in range(8885000,8885009):
            g=Game(seed)
            bots=[policy(seed*4+p,p,cfg()) for p in range(4)]
            for _ in range(16):
                b=bots[g.actor];v=g.view();move=b.choose(v)
                if v.phase=="setup_settlement":
                    state=b.rng.getstate();old=opening(b,v,move)
                    self.assertEqual(state,b.rng.getstate())
                    self.assertIn(move,old)
                    self.assertLessEqual(max(z[0] for z in old.values())-old[move][0],.004)
                    self.assertTrue(all(len(z[1])==len(FEATURES) for z in old.values()))
                g.step(move);g.check_invariants()

    def test_early_tempo_only_uses_legal_close_alternatives(self):
        g=Game(8885018);bots=[policy(11+p,p,cfg(True)) for p in range(4)]
        self.assertLess(len(json.dumps(cfg(True)).encode()),8192)
        for _ in range(16):
            b=bots[g.actor];v=g.view();move=b.choose(v)
            if b.last_tempo_override:
                a,d,_,gap=b.last_tempo_override
                self.assertEqual(move,d)
                self.assertTrue(v.phase=="setup_settlement")
                self.assertGreaterEqual(gap,-b.close_tempo)
                self.assertIn(d,[a for a,*_ in options(b,v,a,b.close_tempo)])
            g.validate(move);g.step(move);g.check_invariants()
        self.assertFalse(options(bots[g.actor],g.view(),g.legal_actions()[0]))

    def test_rival_hidden_hands_do_not_change_opening_score(self):
        game=Game(8885011);game.transfer(None,1,bundle([1]));game.transfer(None,2,bundle([2]))
        b=policy(7,0,cfg())
        a=b.choose(game.view())
        alt=deepcopy(game);alt.players[1].cards,alt.players[2].cards=alt.players[2].cards,alt.players[1].cards
        self.assertEqual(game.view(),alt.view())
        self.assertEqual(opening(b,game.view(),a),opening(b,alt.view(),a))

if __name__=="__main__":unittest.main()
