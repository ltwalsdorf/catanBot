import unittest
from train_same_victim_recipe_denial import hands_after_steal,fit,metrics


class RecipeDenialTest(unittest.TestCase):
    def test_steal_posterior_weights_by_card_multiplicity(self):
        old={ (2,1,0,0,0):1.0 }
        self.assertEqual(hands_after_steal(old,3),{(1,1,0,0,0):2/3,(2,0,0,0,0):1/3})
        self.assertIsNone(hands_after_steal(old,2))

    def test_finish_endpoint_does_not_replace_terminal_training_target(self):
        row=dict(strict=False,position=dict(x=[1]+[0]*9),outcomes=[
            [[0,1,1,50],[0,0,0,51],[1,0,0,52]]]*5)
        out=metrics([row],fit([row]))["0"]
        self.assertEqual((out["anchor_rival_close"],out["pips"],out["exact"]),(5,0,5))

    def test_expanded_recipe_fork_allows_matching_nominal_and_anchor(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from simulator import Action
        from train_same_victim_recipe_pair import capture

        a,b=Action("robber",(1,1)),Action("robber",(2,1))
        v=SimpleNamespace(phase="robber",seat=0,turn=30,scores=(7,9,7,5),
                          actions=(a,b),hand_sizes=(2,5,3,4))
        bot=SimpleNamespace(beliefs=lambda _: {(3,0,0,2,0):1.0},
                            score=lambda _,m: int(m==a))
        with patch("train_same_victim_recipe_pair.recipes",return_value=[(3,0,0,2,0)]), patch(
            "train_same_victim_recipe_pair.value",
            side_effect=lambda _,j,t,h,g: (2,2,.12) if t==1 else (2.1,2,.07)):
            got=capture(bot,v,a,50)
        self.assertEqual(got["actions"],[["robber",[1,1]],["robber",[1,1]],["robber",[2,1]]])
