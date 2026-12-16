import json
from pathlib import Path
from unittest import TestCase
from planning_phase_recombine import HEADS,PhaseRecombineBot,policy,settings
from train_phase_recombine import candidates,extract
from planning_winning_offer import WinningOfferBot

class PhaseRecombineTests(TestCase):
    def test_disabled_modules_only_zero_their_own_weights(self):
        c,_=extract()
        s=settings({**c,"which":"101"})
        self.assertEqual(s[0],(True,c[HEADS[0]]["weight"]))
        self.assertEqual(s[1],(True,0.))
        self.assertEqual(s[2],(True,c[HEADS[2]]["weight"]))
        with self.assertRaises(ValueError):
            settings({**c,"which":"true"})

    def test_mro_runs_base_once(self):
        self.assertEqual(PhaseRecombineBot.__mro__.count(WinningOfferBot),1)
        self.assertEqual([c.__name__ for c in PhaseRecombineBot.__mro__[:5]],
                         ["PhaseRecombineBot","PieceLiquidityBot","OpeningFlexBot","DiscardRouteBot","WinningOfferBot"])

    def test_factorial_preserves_hard_policies(self):
        live=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        pop=candidates(live)
        self.assertEqual(set(pop),{"001","010","011","100","101","110","111"})
        for cfg in pop.values():
            for k in ("commit_finish","winning_offer","trade_defense","parameters"):
                self.assertEqual(cfg[k],live[k])
            self.assertIsInstance(policy(17,0,cfg),PhaseRecombineBot)

    def test_singletons_have_exact_action_sequence(self):
        from planning_discard_route import policy as discard
        from planning_opening_flex import policy as opening
        from planning_piece_liquidity import policy as piece
        from run import Simulation
        live=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        pop=candidates(live)
        inherited,_=extract()
        empty={**pop["001"],"phase_recombine":{**inherited,"which":"000"}}
        for i,(stack,orig,factory) in enumerate((
            (empty,live,policy),
            (pop["100"],{**live,"architecture":"planning-piece-liquidity-v1",HEADS[0]:inherited[HEADS[0]]},piece),
            (pop["010"],{**live,"architecture":"planning-opening-flex-v1",HEADS[1]:inherited[HEADS[1]]},opening),
            (pop["001"],{**live,"architecture":"planning-discard-route-v1",HEADS[2]:inherited[HEADS[2]]},discard),
        )):
            seed=28755242+i
            xs=[]
            for model,make in ((stack,policy),(orig,factory)):
                bots=[(make(seed*4+s,s,model) if s==i else policy(seed*4+s,s,live)) for s in range(4)]
                xs.append(Simulation(seed,bots,resource_observers=True))
            a,b=xs
            for _ in range(20000):
                if a.game.winner is not None:
                    self.assertEqual(a.game.winner,b.game.winner)
                    break
                x,v=a.decision();y,w=b.decision()
                self.assertEqual(v,w)
                first=x.choose(v);second=y.choose(w)
                self.assertEqual(first,second)
                a.advance(first);b.advance(second)
            else:
                self.fail("Single policy parity did not terminate")
