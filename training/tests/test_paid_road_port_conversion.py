from unittest import TestCase
from types import SimpleNamespace
from simulator import bank_rate
import train_paid_road_port_conversion as job


class TestPaidPortSavings(TestCase):
    def test_operational_port_savings_ignore_duplicate(self):
        ports=((0,1,0),(2,3,0))
        self.assertEqual(job.identifies(ports,[None]*4,0,0),[2,0,0,0,0])
        self.assertEqual(job.identifies(ports,[None,None,(0,1),None],0,0),[0]*5)
        g=SimpleNamespace(board=SimpleNamespace(ports=ports),buildings=[(0,1),None,None,None])
        g.rate=lambda j,k:bank_rate(ports,g.buildings,j,k)
        self.assertEqual(job.realized_saving(g,0,0,0),2)
        g.buildings[2]=(0,1)
        self.assertEqual(job.realized_saving(g,0,0,0),0)
