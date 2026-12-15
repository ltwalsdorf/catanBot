from types import SimpleNamespace
import unittest
from unittest.mock import patch
from board import EDGES,INCIDENT,POINTS
from planning_award_block import AwardBlockBot, WinningOfferBot, configure, menu, policy_metrics, reach
from simulator import Action,available_road_sites,longest_road


def chain(n):
    def walk(v,vs,es):
        if len(es)==n:return vs,es
        for e in INCIDENT[v]:
            x=next(s for s in EDGES[e] if s!=v)
            if x in vs:continue
            p=walk(x,(*vs,x),(*es,e))
            if p:return p
        return None
    for v in range(len(POINTS)):
        p=walk(v,(v,),())
        if p:return p
    raise AssertionError("No test chain")


class AwardBlockTests(unittest.TestCase):
    def test_consuming_shared_edge_closes_rival_road_award(self):
        vs,es=chain(5)
        b=[None]*len(POINTS);r=[None]*len(EDGES)
        for e in es[:4]:r[e]=1
        extension=es[4]
        for v in vs[:5]:
            for e in INCIDENT[v]:
                if r[e] is None and e!=extension:r[e]=2
        b[vs[5]]=(0,1)
        b=tuple(b);r=tuple(r)
        self.assertIn(extension,available_road_sites(b,r,0))
        self.assertEqual(reach(b,r,1),5)
        after=r[:extension]+(0,)+r[extension+1:]
        self.assertEqual(longest_road(b,after,1),4)
        self.assertEqual(reach(b,after,1),4)
        v=SimpleNamespace(seat=0,buildings=b,roads=r,road_award=None,scores=(5,7,4,5))
        self.assertGreater(policy_metrics(v,after,False)-policy_metrics(v,r,False),
                           policy_metrics(v,after,True)-policy_metrics(v,r,True))

    def test_rejects_negotiations_and_protected_moves(self):
        a=Action("end")
        for updates,l in (({"phase":"setup_road"},False),({"offer":object()},False),({},True)):
            v=SimpleNamespace(**{**dict(phase="main",turn=40,offer=None,scores=(4,6,7,8),seat=0),**updates})
            b=SimpleNamespace(last_certificate=(),last_winning_quote=())
            self.assertEqual(menu(b,v,a,l,"block"),())

    def test_pilot_and_runtime_agree_on_unlocked_block_and_locked_twin(self):
        import train_award_block as trainer

        vs, es = chain(7)
        buildings = [None] * len(POINTS)
        roads = [None] * len(EDGES)
        for e in es[:4]:
            roads[e] = 1
        for e in es[5:]:
            roads[e] = 0
        extension = es[4]
        for vertex in vs[:5]:
            for e in INCIDENT[vertex]:
                if roads[e] is None and e != extension:
                    roads[e] = 2
        buildings[vs[-1]] = (0, 1)
        anchor = Action("end")
        alternate = Action("road", (extension,))
        legal_roads = available_road_sites(tuple(buildings), tuple(roads), 0)
        self.assertIn(extension, legal_roads)
        v = SimpleNamespace(seat=0, buildings=tuple(buildings), roads=tuple(roads),
                            actions=(anchor, *(Action("road", (e,)) for e in legal_roads)),
                            road_award=None, scores=(5, 7, 4, 5), phase="main", offer=None, turn=40)
        for locked in (False, True):
            b = AwardBlockBot.__new__(AwardBlockBot)
            b.cert_queue = (anchor,) if locked else ()
            b.last_certificate = b.last_winning_quote = ()
            b.block_turn = -1
            b.score = lambda view, action, lengths: (0 if action == anchor
                                                      else -1 if action == alternate else -3)
            for mode in ("block", "growth"):
                b.award_block = (mode, 2.)
                self.assertEqual(bool(menu(b, v, anchor, locked=locked, mode=mode)), not locked)
                with patch.object(WinningOfferBot, "choose", return_value=anchor):
                    self.assertEqual(b.choose(v), alternate if not locked and mode == "block" else anchor)
                b.block_turn = -1

            def advance(action):
                self.assertEqual(action, anchor)
                g.winner = 0

            g = SimpleNamespace(winner=None)
            sim = SimpleNamespace(game=g, decision=lambda: (b, v), advance=advance)
            # Freeze only the incumbent action and harness. Exercise the real menu.
            with patch.object(b, "choose", return_value=anchor), \
                 patch.object(trainer, "Simulation", return_value=sim), \
                 patch.object(trainer.core, "seats_for", return_value=()):
                row = trainer.pilot({}, (424204, 0, 0))
            self.assertEqual(row[3]["2.0"], {"untouched" if locked else "joint_only": 1})

    def test_bad_controls_and_weight(self):
        self.assertEqual(configure({"mode":"block","weight":4.}),("block",4.))
        for v in (False,-.1,6,float("inf"),float("nan")):
            with self.assertRaises(ValueError):
                configure({"mode":"growth","weight":v})

if __name__=="__main__":unittest.main()
