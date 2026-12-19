from unittest import TestCase
import test_joint_opening_port_portfolio as job

class TestJointRoadPortfolio(TestCase):
    def test_geometry_and_joint_can_disagree(self):
        arms=[dict(nonport=4,pips=9,geometry=6,joint=0),
              dict(nonport=3,pips=8,geometry=6,joint=6)]
        self.assertEqual(job.choices(arms,0),dict(geometry=0,joint=1))
        self.assertEqual(job.choices(arms,3),dict(geometry=0,joint=0))

    def test_guards_and_no_large_portfolio_loss(self):
        a=dict(nonport=4,pips=9,geometry=6,joint=1)
        b=dict(nonport=2,pips=9,geometry=9,joint=9)
        self.assertEqual(job.choices([a,b],0),dict(geometry=0,joint=0))
        self.assertEqual(job.choices([a,dict(b,nonport=4,pips=6)],0),dict(geometry=0,joint=0))
