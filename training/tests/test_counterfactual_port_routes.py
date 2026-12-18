from unittest import TestCase
import check_counterfactual_port_routes as job


class TestMatchedRoutes(TestCase):
    def test_radius_supply_and_nonport_guards(self):
        a=dict(site=1,d=1,pips=6,generic=False,supply=5)
        b=dict(a,site=2,d=1,pips=8,supply=4)
        self.assertTrue(job.compatible(a,b,3,2))
        self.assertFalse(job.compatible(a,b,3,1))
        self.assertFalse(job.compatible(a,dict(b,d=2),3,2))
        self.assertFalse(job.compatible(a,dict(b,generic=True),3,2))
        self.assertFalse(job.compatible(a,dict(b,supply=2),3,2))
        self.assertFalse(job.compatible(a,dict(b,site=1),3,2))

    def test_frozen_margin(self):
        a=dict(site=1,d=1,pips=6,generic=False,supply=5,prob=dict(shadow=.8,proximity=.6))
        b=dict(a,site=2,prob=dict(shadow=.5,proximity=.5))
        arms=[dict(edge=i,nonport=2,targets=[q]) for i,q in enumerate((a,b))]
        self.assertEqual(job.select(arms,"shadow")[1:],[1,1,2])
        self.assertIsNone(job.select(arms,"proximity"))
