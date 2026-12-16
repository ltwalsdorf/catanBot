from dataclasses import replace
from unittest import TestCase

from planning_graph_student import DIM, NODE, WIDTH, context, menu, read, value, vector
from simulator import Action, Game

class GraphStudentTests(TestCase):
    def setUp(self):
        self.v=Game(155).view()
        self.zero=dict(w=[[0.]*DIM for _ in range(WIDTH)],b=[0.]*WIDTH,out=[0.]*WIDTH,
                       messages=True,mix=1.,floor=.04,guard=2.)

    def test_graph_features_ignore_unrelated_events(self):
        a=self.v.actions[0]
        v=replace(self.v,events=())
        self.assertEqual(len(vector(v,a,context(v))),DIM)
        self.assertEqual(vector(v,a,context(v)),vector(self.v,a,context(self.v)))

    def test_local_ablation_ignores_message_channels(self):
        x=[0.]*DIM
        x[NODE*2]=1.
        self.zero["w"][0][NODE*2]=1.
        self.zero["out"][0]=1.
        self.assertGreater(value(read(self.zero),x),0)
        self.assertEqual(value(read({**self.zero,"messages":False}),x),0)

    def test_malformed_checkpoint_refused(self):
        bad={**self.zero,"b":[float("nan")]*WIDTH}
        with self.assertRaises(ValueError):read(bad)

    def test_menu_only_same_legal_kind_and_protects_certificate(self):
        class Bot:
            last_certificate=False
            last_winning_quote=False
            def score(self,v,a):return 1.
        b=Bot()
        a=Action("settlement",(0,))
        v=replace(self.v,actions=(a,Action("settlement",(1,)),Action("road",(2,))))
        self.assertEqual(menu(b,v,a),((0.,v.actions[1]),))
        self.assertEqual(menu(b,v,a,True),())
        b.last_winning_quote=True
        self.assertEqual(menu(b,v,a),())
