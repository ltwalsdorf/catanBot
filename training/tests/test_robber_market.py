"""Check economic inputs, legality and protection of winning continuations."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch
from board import TILES
from simulator import Action,Game
from planning_robber_market import ARCH,FEATURES,footprint,options,policy
from planning_winning_offer import WinningOfferBot

class MarketTest(unittest.TestCase):
    def make(self):
        g=Game(114773);g.turn=16;g.phase="robber";g.resume_phase="main"
        tile=next(i for i,n in enumerate(g.board.numbers) if n)
        g.buildings[TILES[tile][0]]=(1,2)
        g.players[1].cards=[1,1,0,0,0]
        g.bank=[18,18,19,19,19]
        p=Path(__file__).resolve().parents[2]/'docs/models/planning-robust-evolution-70.json'
        c=json.loads(p.read_text());c.update(architecture=ARCH,robber_market={
          'weights':[1.]+[0.]*(len(FEATURES)-1),'floor':.03,'width':8,'mode':'all'})
        return g,tile,policy(1,0,c)

    def test_city_production_is_removed_at_a_block(self):
        g,tile,b=self.make();v=g.view()
        f,gross=footprint(v.board,v.buildings)
        r=v.board.resources[tile]
        self.assertAlmostEqual(f[tile][1][r],2*(6-abs(7-v.board.numbers[tile]))/36)
        self.assertAlmostEqual(f[tile][1][r],gross[1][r])
        a=Action('robber',(tile,1))
        available=dict(options(b,v,a))
        self.assertEqual(set(available),set(v.actions))
        other=next(x for x in available if x.args[0]!=tile)
        self.assertLess(available[other][3],0)  # Moving off the city restores leader income.
        self.assertEqual(len(available[other]),len(FEATURES))

    def test_protected_suffix_is_not_overridden(self):
        g,tile,b=self.make();v=g.view()
        a=Action('robber',(tile,1))
        def parent(s,v):s.last_certificate=();s.last_winning_quote=();return a
        with patch.object(WinningOfferBot,'choose',parent):
            change=b.choose(v)
            self.assertNotEqual(change,a)
            self.assertIn(change,v.actions)
            b.cert_queue=(a,);b.cert_turn=v.turn
            self.assertEqual(b.choose(v),a)
