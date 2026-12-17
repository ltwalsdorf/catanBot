"""A reservation has to survive the exact move payment."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
import training
from board import Board,POINTS,EDGES
from simulator import Action
from train_preserved_build_rank import initial,preserves


class PreservedBuildTests(unittest.TestCase):
    def test_purchase_must_leave_exact_city_funded(self):
        board=Board((None,)*19,(0,)*19,())
        b=((0,1),)+(None,)*(len(POINTS)-1)
        v=SimpleNamespace(board=board,buildings=b,roads=(None,)*len(EDGES),seat=0,
                          hand=(0,0,1,3,4),bank=(10,)*5,scores=(3,2,2,2),road_award=None)
        root=initial(v)
        buy=Action("buy")
        self.assertTrue(preserves(v,root,Action("city",(0,)),buy))
        self.assertFalse(preserves(v,root,Action("city",(1,)),buy))
        self.assertFalse(preserves(v,replace(root,hand=(0,0,1,2,3)),Action("city",(0,)),buy))


if __name__=="__main__":
    unittest.main()
