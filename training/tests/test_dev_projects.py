import json
from pathlib import Path
from unittest import TestCase
from planning_dev_projects import ARCH,KEYS,configure,matches,plan,policy,selected_cards
from simulator import Action,Game,bundle
from board import NEIGHBORS

MODEL=(Path(__file__).resolve().parents[2] / 'docs')/"models"/"planning-robust-evolution-70.json"

class DevProjectTests(TestCase):
    def game(self):
        g=Game(34);g.phase="main";g.turn=8
        sites=[4]
        for i in range(len(g.buildings)):
            if i not in sites and not any(i in NEIGHBORS[j] for j in sites):
                sites.append(i)
                if len(sites)>=3:break
        for v in sites:g.buildings[v]=(0,1)
        g.transfer(None,0,bundle([4,4,4]))
        g.players[0].development.append(("plenty",0));g.deck.remove("plenty")
        return g

    def test_plenty_project_materializes_and_matches_every_snapshot(self):
        g=self.game()
        line,states,edge=plan(g.view(),Action("end"),(4,4,1.2,.8,.2,.8,"all"))
        self.assertGreater(edge,0)
        self.assertEqual([a.kind for a in line],["plenty","city"])
        before=g.score(0,True);rng=g.rng.getstate()
        for a,s in zip(line,states):
            g.validate(a);g.step(a);g.check_invariants()
            self.assertTrue(matches(g.view(seat=0),s))
        self.assertEqual(g.score(0,True),before+1)
        self.assertEqual(g.rng.getstate(),rng)

    def test_pre_roll_and_new_card_cannot_seed_project(self):
        g=self.game();g.phase="roll"
        self.assertEqual(selected_cards(g.view(),"all"),())
        g.phase="main";g.players[0].development=[("plenty",g.turn)]
        self.assertEqual(selected_cards(g.view(),"cards"),())
        self.assertEqual(plan(g.view(),Action("end"),(4,4,1.2,.8,.2,.8,"all")),())

    def test_configuration_and_fresh_runtime(self):
        w=dict(zip(KEYS,(4,4,1.2,.8,.2,.8,"all")))
        self.assertEqual(configure(w),tuple(w.values()))
        for invalid in ({**w,"width":True},{**w,"depth":6},{**w,"quality":float("nan")}):
            with self.assertRaises(ValueError):configure(invalid)
        cfg={**json.loads(MODEL.read_text()),"architecture":ARCH,"dev_projects":w}
        for p in range(4):self.assertEqual(policy(8,p,cfg).projects,tuple(w.values()))

    def test_changed_public_hand_cancels_the_queued_project(self):
        from unittest.mock import patch
        from planning_winning_offer import WinningOfferBot
        w=dict(zip(KEYS,(4,4,1.2,.8,.2,.8,"all")))
        cfg={**json.loads(MODEL.read_text()),"architecture":ARCH,"dev_projects":w}
        bot=policy(8,0,cfg);g=self.game()
        bot.last_certificate=bot.last_winning_quote=()
        with patch.object(WinningOfferBot,"choose",return_value=Action("end")):
            a=bot.choose(g.view())
            self.assertEqual(a.kind,"plenty")
            self.assertTrue(bot.tail)
            g.step(a)
            g.transfer(None,0,bundle([0]))
            self.assertEqual(bot.choose(g.view()),Action("end"))
            self.assertEqual(bot.tail,())
            self.assertEqual(bot.project_steps,0)
